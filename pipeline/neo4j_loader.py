"""
Neo4j data loader for the pharmaceutical pipeline knowledge graph.

Handles loading document structure and extracted entities into Neo4j.
Phase 1: Lexical graph (Document → Pages with text/images)
Phase 2: Entity extraction and relationships
"""

from datetime import date
from typing import List, Dict, Optional
from pathlib import Path

from neo4j import GraphDatabase, Driver, Session
import structlog

from pipeline.pdf_processor import DocumentData, PageData
from pipeline.models import PageExtractionOutput
import uuid

logger = structlog.get_logger()


class Neo4jLoader:
    """Load processed documents and entities into Neo4j.
    
    Handles creation of Document, Page, Company nodes and their relationships.
    Implements upsert logic to handle document updates and replacements.
    
    Example:
        >>> from neo4j import GraphDatabase
        >>> driver = GraphDatabase.driver(uri, auth=(user, pass))
        >>> loader = Neo4jLoader(driver)
        >>> loader.load_document_structure(doc_data, company_name, metadata)
    """
    
    def __init__(self, driver: Driver):
        """Initialize Neo4j loader.
        
        Args:
            driver: Neo4j driver instance
        """
        self.driver = driver
        logger.info("Neo4jLoader initialized")
    
    def document_exists(self, document_id: str) -> bool:
        """Check if a document already exists in the database.
        
        Args:
            document_id: Unique document identifier
        
        Returns:
            True if document exists, False otherwise
        """
        
        query = """
        MATCH (d:Document {id: $document_id})
        RETURN count(d) > 0 as exists
        """
        
        with self.driver.session() as session:
            result = session.run(query, document_id=document_id)
            return result.single()["exists"]
    
    def load_document_structure(
        self,
        doc_data: DocumentData,
        company_name: str,
        doc_name: str,
        doc_date: date,
        doc_type: str,
        url: Optional[str] = None
    ) -> Dict[str, any]:
        """Load document structure into Neo4j (Phase 1: Lexical Graph).
        
        Creates:
        - Company node (merged, won't duplicate)
        - Document node with metadata
        - Page nodes with text and images
        - Relationships: (Company)-[:PUBLISHED]->(Document)-[:HAS_PAGE]->(Page)
        - Relationships: (Page)-[:NEXT]->(Page) for sequential navigation
        
        Args:
            doc_data: Processed document data from PDFProcessor
            company_name: Publishing company name
            doc_name: Document name
            doc_date: Document publication date
            doc_type: Document type (e.g., "Pipeline Update")
            url: Optional document URL
        
        Returns:
            Dictionary with loading statistics
        
        Example:
            >>> stats = loader.load_document_structure(
            ...     doc_data=processed_doc,
            ...     company_name="AbbVie",
            ...     doc_name="Pipeline Update 2024",
            ...     doc_date=date(2024, 2, 2),
            ...     doc_type="Pipeline Update"
            ... )
            >>> print(f"Loaded {stats['pages_created']} pages")
        """
        
        logger.info(
            "Loading document structure",
            document_id=doc_data.document_id,
            company=company_name,
            total_pages=doc_data.total_pages
        )
        
        with self.driver.session() as session:
            # Create Company node (MERGE to avoid duplicates)
            self._create_company(session, company_name)
            
            # Create Document node
            self._create_document(
                session,
                document_id=doc_data.document_id,
                company_name=company_name,
                doc_name=doc_name,
                doc_date=doc_date,
                doc_type=doc_type,
                location=str(doc_data.file_path),
                url=url
            )
            
            # Create Page nodes and relationships
            pages_created = self._create_pages(
                session,
                document_id=doc_data.document_id,
                pages=doc_data.pages
            )
            
            # Create NEXT relationships between consecutive pages
            next_rels_created = self._create_next_relationships(
                session,
                document_id=doc_data.document_id,
                total_pages=doc_data.total_pages
            )
        
        stats = {
            "document_id": doc_data.document_id,
            "company": company_name,
            "pages_created": pages_created,
            "next_relationships": next_rels_created
        }
        
        logger.info(
            "Document structure loaded successfully",
            **stats
        )
        
        return stats
    
    def _create_company(
        self,
        session: Session,
        company_name: str
    ) -> None:
        """Create or merge Company node.
        
        Args:
            session: Neo4j session
            company_name: Company name
        """
        
        query = """
        MERGE (c:Company {name: $company_name})
        RETURN c.name as name
        """
        
        result = session.run(query, company_name=company_name)
        result.single()
        
        logger.debug(
            "Company node created/merged",
            company=company_name
        )
    
    def _create_document(
        self,
        session: Session,
        document_id: str,
        company_name: str,
        doc_name: str,
        doc_date: date,
        doc_type: str,
        location: str,
        url: Optional[str]
    ) -> None:
        """Create Document node and link to Company.
        
        Args:
            session: Neo4j session
            document_id: Unique document ID
            company_name: Publishing company
            doc_name: Document name
            doc_date: Publication date
            doc_type: Document type
            location: File path
            url: Optional URL
        """
        
        query = """
        MATCH (c:Company {name: $company_name})
        CREATE (d:Document {
            id: $document_id,
            name: $doc_name,
            company: $company_name,
            date: $doc_date,
            documentType: $doc_type,
            location: $location,
            url: $url
        })
        CREATE (c)-[:PUBLISHED]->(d)
        RETURN d.id as id
        """
        
        result = session.run(
            query,
            document_id=document_id,
            company_name=company_name,
            doc_name=doc_name,
            doc_date=doc_date,
            doc_type=doc_type,
            location=location,
            url=url
        )
        result.single()
        
        logger.debug(
            "Document node created",
            document_id=document_id
        )
    
    def _create_pages(
        self,
        session: Session,
        document_id: str,
        pages: List[PageData]
    ) -> int:
        """Create Page nodes and link to Document.
        
        Uses batched transaction for performance.
        
        Args:
            session: Neo4j session
            document_id: Parent document ID
            pages: List of PageData objects
        
        Returns:
            Number of pages created
        """
        
        # Batch page creation for performance
        query = """
        MATCH (d:Document {id: $document_id})
        UNWIND $pages_data as page_data
        CREATE (p:Page {
            id: page_data.id,
            pageNumber: page_data.page_number,
            extractedText: page_data.extracted_text,
            extractedImage: page_data.extracted_image
        })
        CREATE (d)-[:HAS_PAGE]->(p)
        """
        
        # Prepare page data for batch insert
        pages_data = [
            {
                "id": f"{document_id}_p{page.page_number}",
                "page_number": page.page_number,
                "extracted_text": page.extracted_text,
                "extracted_image": page.image_base64
            }
            for page in pages
        ]
        
        session.run(
            query,
            document_id=document_id,
            pages_data=pages_data
        )
        
        logger.debug(
            "Page nodes created",
            document_id=document_id,
            count=len(pages)
        )
        
        return len(pages)
    
    def _create_next_relationships(
        self,
        session: Session,
        document_id: str,
        total_pages: int
    ) -> int:
        """Create NEXT relationships between consecutive pages.
        
        Links Page[n] -> Page[n+1] for sequential navigation.
        
        Args:
            session: Neo4j session
            document_id: Document ID
            total_pages: Total number of pages
        
        Returns:
            Number of NEXT relationships created
        """
        
        if total_pages <= 1:
            return 0
        
        query = """
        MATCH (d:Document {id: $document_id})
        MATCH (d)-[:HAS_PAGE]->(p1:Page)
        MATCH (d)-[:HAS_PAGE]->(p2:Page)
        WHERE p2.pageNumber = p1.pageNumber + 1
        CREATE (p1)-[:NEXT]->(p2)
        RETURN count(*) as rels_created
        """
        
        result = session.run(query, document_id=document_id)
        count = result.single()["rels_created"]
        
        logger.debug(
            "NEXT relationships created",
            document_id=document_id,
            count=count
        )
        
        return count
    
    def get_document_pages(
        self,
        document_id: str
    ) -> List[Dict[str, any]]:
        """Retrieve all pages for a document from Neo4j.
        
        Useful for verification and debugging.
        
        Args:
            document_id: Document ID
        
        Returns:
            List of page dictionaries with metadata
        """
        
        query = """
        MATCH (d:Document {id: $document_id})-[:HAS_PAGE]->(p:Page)
        RETURN p.id as id, 
               p.pageNumber as page_number,
               length(p.extractedText) as text_length,
               length(p.extractedImage) as image_size
        ORDER BY p.pageNumber
        """
        
        with self.driver.session() as session:
            result = session.run(query, document_id=document_id)
            pages = [dict(record) for record in result]
        
        logger.debug(
            "Retrieved document pages",
            document_id=document_id,
            count=len(pages)
        )
        
        return pages
    
    def verify_document_structure(
        self,
        document_id: str
    ) -> Dict[str, any]:
        """Verify document structure in Neo4j.
        
        Checks that all nodes and relationships were created correctly.
        
        Args:
            document_id: Document ID
        
        Returns:
            Verification statistics dictionary
        """
        
        queries = {
            "document_exists": """
                MATCH (d:Document {id: $document_id})
                RETURN count(d) as count
            """,
            "page_count": """
                MATCH (d:Document {id: $document_id})-[:HAS_PAGE]->(p:Page)
                RETURN count(p) as count
            """,
            "next_relationships": """
                MATCH (d:Document {id: $document_id})-[:HAS_PAGE]->(p1:Page)
                      -[:NEXT]->(p2:Page)
                RETURN count(*) as count
            """,
            "company_link": """
                MATCH (c:Company)-[:PUBLISHED]->(d:Document {id: $document_id})
                RETURN c.name as company
            """
        }
        
        results = {}
        with self.driver.session() as session:
            for key, query in queries.items():
                result = session.run(query, document_id=document_id)
                record = result.single()
                if record:
                    results[key] = dict(record)
        
        logger.info(
            "Document structure verification",
            document_id=document_id,
            **results
        )
        
        return results
    
    # ============================================
    # PHASE 2: ENTITY AND RELATIONSHIP LOADING
    # ============================================
    
    def load_page_extraction(
        self,
        extraction: PageExtractionOutput,
        document_id: str,
        page_number: int
    ) -> Dict[str, int]:
        """Load extracted entities and relationships from a page into Neo4j.
        
        Args:
            extraction: PageExtractionOutput from LLM
            document_id: Document ID
            page_number: Page number
        
        Returns:
            Dictionary with counts of entities and relationships created
        """
        
        logger.info(
            "Loading page extraction",
            document_id=document_id,
            page_number=page_number
        )
        
        page_id = f"{document_id}_p{page_number}"
        
        with self.driver.session() as session:
            stats = {}
            
            # Load entities
            stats.update(self._load_molecules(session, extraction.entities.get("molecules", []), page_id))
            stats.update(self._load_combinations(session, extraction.entities.get("combinations", []), page_id))
            stats.update(self._load_targets(session, extraction.entities.get("targets", []), page_id))
            stats.update(self._load_diseases(session, extraction.entities.get("diseases", []), page_id))
            stats.update(self._load_biomarkers(session, extraction.entities.get("biomarkers", []), page_id))
            stats.update(self._load_indications(session, extraction.entities.get("indications", []), page_id))
            stats.update(self._load_clinical_trials(session, extraction.entities.get("clinical_trials", []), page_id))
            stats.update(self._load_milestones(session, extraction.entities.get("milestones", []), page_id, document_id))
            stats.update(self._load_partnerships(session, extraction.entities.get("partnerships", []), page_id))
            
            # Load relationships
            stats.update(self._load_mechanisms(session, extraction.entities.get("mechanisms", []), page_id))
            stats.update(self._load_molecule_has_mechanism(session, extraction.relationships.get("molecule_has_mechanism", [])))
            stats.update(self._load_molecule_treats_indication(session, extraction.relationships.get("molecule_treats_indication", [])))
            stats.update(self._load_molecule_in_trial(session, extraction.relationships.get("molecule_in_trial", [])))
            stats.update(self._load_combination_includes_molecule(session, extraction.relationships.get("combination_includes_molecule", [])))
            stats.update(self._load_partnership_for_molecule(session, extraction.relationships.get("partnership_for_molecule", [])))
        
        logger.info(
            "Page extraction loaded",
            document_id=document_id,
            page_number=page_number,
            **stats
        )
        
        return stats
    
    def _load_molecules(self, session: Session, molecules: list, page_id: str) -> Dict[str, int]:
        """Load molecule entities.
        
        Creates:
        - Molecule nodes (by name)
        - Modality nodes (by name)
        - Relationships: (Molecule)-[:HAS_MODALITY]->(Modality)
        - Provenance: (Molecule)-[:EXTRACTED_FROM]->(Page)
        
        Note: modality_name is NOT stored as a property on Molecule, only used to create HAS_MODALITY relationship
        """
        if not molecules:
            return {"molecules": 0}
        
        query = """
        MATCH (p:Page {id: $page_id})
        UNWIND $molecules as mol
        MERGE (m:Molecule {name: mol.name})
        ON CREATE SET
            m.genericName = mol.generic_name,
            m.brandName = mol.brand_name,
            m.internalCode = mol.internal_code
        ON MATCH SET
            m.genericName = COALESCE(mol.generic_name, m.genericName),
            m.brandName = COALESCE(mol.brand_name, m.brandName),
            m.internalCode = COALESCE(mol.internal_code, m.internalCode)
        MERGE (m)-[:EXTRACTED_FROM]->(p)
        WITH m, mol
        WHERE mol.modality_name IS NOT NULL
        MERGE (mod:Modality {name: mol.modality_name})
        MERGE (m)-[:HAS_MODALITY]->(mod)
        RETURN count(DISTINCT m) as count
        """
        
        molecules_data = [
            {
                "name": m.name,
                "generic_name": m.generic_name,
                "brand_name": m.brand_name,
                "internal_code": m.internal_code,
                "modality_name": m.modality_name
            }
            for m in molecules
        ]
        
        result = session.run(query, page_id=page_id, molecules=molecules_data)
        count = result.single()["count"]
        return {"molecules": count}
    
    def _load_combinations(self, session: Session, combinations: list, page_id: str) -> Dict[str, int]:
        """Load combination entities."""
        if not combinations:
            return {"combinations": 0}
        
        query = """
        MATCH (p:Page {id: $page_id})
        UNWIND $combinations as combo
        MERGE (c:Combination {id: combo.id})
        ON CREATE SET
            c.name = combo.name,
            c.description = combo.description
        MERGE (c)-[:EXTRACTED_FROM]->(p)
        RETURN count(DISTINCT c) as count
        """
        
        combinations_data = [
            {
                "id": str(uuid.uuid4()),
                "name": c.name,
                "description": c.description
            }
            for c in combinations
        ]
        
        result = session.run(query, page_id=page_id, combinations=combinations_data)
        count = result.single()["count"]
        return {"combinations": count}
    
    def _load_targets(self, session: Session, targets: list, page_id: str) -> Dict[str, int]:
        """Load target entities."""
        if not targets:
            return {"targets": 0}
        
        query = """
        MATCH (p:Page {id: $page_id})
        UNWIND $targets as tgt
        MERGE (t:Target {name: tgt.name})
        MERGE (t)-[:EXTRACTED_FROM]->(p)
        RETURN count(DISTINCT t) as count
        """
        
        targets_data = [{"name": t.name} for t in targets]
        
        result = session.run(query, page_id=page_id, targets=targets_data)
        count = result.single()["count"]
        return {"targets": count}
    
    def _load_diseases(self, session: Session, diseases: list, page_id: str) -> Dict[str, int]:
        """Load disease entities and therapeutic areas.
        
        Creates:
        - Disease nodes (by name)
        - TherapeuticArea nodes (by name)
        - Relationships: (Disease)-[:IN_THERAPEUTIC_AREA]->(TherapeuticArea) for each area
        - Provenance: (Disease)-[:EXTRACTED_FROM]->(Page)
        
        Note: therapeutic_areas is now a list, so a disease can belong to multiple therapeutic areas
        """
        if not diseases:
            return {"diseases": 0, "therapeutic_areas": 0}
        
        query = """
        MATCH (p:Page {id: $page_id})
        UNWIND $diseases as dis
        MERGE (d:Disease {name: dis.name})
        MERGE (d)-[:EXTRACTED_FROM]->(p)
        WITH d, dis
        WHERE dis.therapeutic_areas IS NOT NULL AND size(dis.therapeutic_areas) > 0
        UNWIND dis.therapeutic_areas as ta_name
        MERGE (ta:TherapeuticArea {name: ta_name})
        MERGE (d)-[:IN_THERAPEUTIC_AREA]->(ta)
        RETURN count(DISTINCT d) as disease_count, count(DISTINCT ta) as ta_count
        """
        
        diseases_data = [
            {
                "name": d.name,
                "therapeutic_areas": d.therapeutic_areas
            }
            for d in diseases
        ]
        
        result = session.run(query, page_id=page_id, diseases=diseases_data)
        record = result.single()
        return {
            "diseases": record["disease_count"] if record["disease_count"] else len(diseases),
            "therapeutic_areas": record["ta_count"] if record["ta_count"] else 0
        }
    
    def _load_biomarkers(self, session: Session, biomarkers: list, page_id: str) -> Dict[str, int]:
        """Load biomarker entities."""
        if not biomarkers:
            return {"biomarkers": 0}
        
        query = """
        MATCH (p:Page {id: $page_id})
        UNWIND $biomarkers as bio
        MERGE (b:Biomarker {name: bio.name})
        ON CREATE SET b.expression = bio.expression
        ON MATCH SET b.expression = COALESCE(bio.expression, b.expression)
        MERGE (b)-[:EXTRACTED_FROM]->(p)
        RETURN count(DISTINCT b) as count
        """
        
        biomarkers_data = [
            {
                "name": b.name,
                "expression": b.expression
            }
            for b in biomarkers
        ]
        
        result = session.run(query, page_id=page_id, biomarkers=biomarkers_data)
        count = result.single()["count"]
        return {"biomarkers": count}
    
    def _load_indications(self, session: Session, indications: list, page_id: str) -> Dict[str, int]:
        """Load indication entities and link to diseases/biomarkers."""
        if not indications:
            return {"indications": 0}
        
        query = """
        MATCH (p:Page {id: $page_id})
        UNWIND $indications as ind
        MERGE (i:Indication {id: ind.id})
        ON CREATE SET
            i.description = ind.description,
            i.lineOfTherapy = ind.line_of_therapy,
            i.setting = ind.setting
        MERGE (i)-[:EXTRACTED_FROM]->(p)
        WITH i, ind
        MATCH (d:Disease {name: ind.disease_name})
        MERGE (i)-[:FOR_DISEASE]->(d)
        WITH i, ind
        WHERE ind.biomarker_names IS NOT NULL
        UNWIND ind.biomarker_names as biomarker_name
        MATCH (b:Biomarker {name: biomarker_name})
        MERGE (i)-[:REQUIRES_BIOMARKER]->(b)
        RETURN count(DISTINCT i) as count
        """
        
        indications_data = [
            {
                "id": str(uuid.uuid4()),
                "description": i.description,
                "disease_name": i.disease_name,
                "line_of_therapy": i.line_of_therapy,
                "setting": i.setting,
                "biomarker_names": i.biomarker_names
            }
            for i in indications
        ]
        
        result = session.run(query, page_id=page_id, indications=indications_data)
        count = result.single()["count"]
        return {"indications": count}
    
    def _load_clinical_trials(self, session: Session, trials: list, page_id: str) -> Dict[str, int]:
        """Load clinical trial entities."""
        if not trials:
            return {"clinical_trials": 0}
        
        query = """
        MATCH (p:Page {id: $page_id})
        UNWIND $trials as trial
        MERGE (ct:ClinicalTrial {id: trial.id})
        ON CREATE SET
            ct.nctId = trial.nct_id,
            ct.studyName = trial.study_name,
            ct.phase = trial.phase,
            ct.status = trial.status,
            ct.estimatedCompletion = trial.estimated_completion
        ON MATCH SET
            ct.nctId = COALESCE(trial.nct_id, ct.nctId),
            ct.studyName = COALESCE(trial.study_name, ct.studyName),
            ct.phase = COALESCE(trial.phase, ct.phase),
            ct.status = COALESCE(trial.status, ct.status),
            ct.estimatedCompletion = COALESCE(trial.estimated_completion, ct.estimatedCompletion)
        MERGE (ct)-[:EXTRACTED_FROM]->(p)
        WITH ct, trial
        WHERE trial.regions IS NOT NULL
        UNWIND trial.regions as region
        MERGE (g:Geography {region: region})
        MERGE (ct)-[:IN_REGION]->(g)
        RETURN count(DISTINCT ct) as count
        """
        
        trials_data = [
            {
                "id": t.nct_id or t.study_name or str(uuid.uuid4()),
                "nct_id": t.nct_id,
                "study_name": t.study_name,
                "phase": t.phase,
                "status": t.status,
                "estimated_completion": t.estimated_completion,
                "regions": t.regions
            }
            for t in trials
        ]
        
        result = session.run(query, page_id=page_id, trials=trials_data)
        count = result.single()["count"]
        return {"clinical_trials": count}
    
    def _load_milestones(self, session: Session, milestones: list, page_id: str, document_id: str) -> Dict[str, int]:
        """Load milestone entities and geography regions.
        
        Creates:
        - Milestone nodes (by auto-generated ID)
        - Geography nodes (by region code - ISO 3166-1 alpha-3)
        - Relationships: (Milestone)-[:IN_REGION]->(Geography) for each region
        - Provenance: (Milestone)-[:EXTRACTED_FROM]->(Page)
        
        Note: regions is now a list, so a milestone can be in multiple regions
        """
        if not milestones:
            return {"milestones": 0}
        
        query = """
        MATCH (p:Page {id: $page_id})
        UNWIND $milestones as ms
        MERGE (m:Milestone {id: ms.id})
        ON CREATE SET
            m.type = ms.milestone_type,
            m.date = ms.date_text,
            m.status = ms.status,
            m.description = ms.description
        MERGE (m)-[:EXTRACTED_FROM]->(p)
        WITH m, ms
        WHERE ms.regions IS NOT NULL AND size(ms.regions) > 0
        UNWIND ms.regions as region_code
        MERGE (g:Geography {region: region_code})
        MERGE (m)-[:IN_REGION]->(g)
        RETURN count(DISTINCT m) as count
        """
        
        milestones_data = [
            {
                "id": str(uuid.uuid4()),
                "milestone_type": m.milestone_type,
                "date_text": m.date_text,
                "status": m.status,
                "regions": m.regions,
                "description": m.description
            }
            for m in milestones
        ]
        
        result = session.run(query, page_id=page_id, milestones=milestones_data)
        count = result.single()["count"]
        return {"milestones": count}
    
    def _load_partnerships(self, session: Session, partnerships: list, page_id: str) -> Dict[str, int]:
        """Load partnership entities."""
        if not partnerships:
            return {"partnerships": 0}
        
        query = """
        MATCH (p:Page {id: $page_id})
        MATCH (p)<-[:HAS_PAGE]-(d:Document)<-[:PUBLISHED]-(c:Company)
        UNWIND $partnerships as part
        MERGE (partnership:Partnership {id: part.id})
        ON CREATE SET
            partnership.partnerName = part.partner_name,
            partnership.type = part.partnership_type,
            partnership.description = part.description
        MERGE (partnership)-[:EXTRACTED_FROM]->(p)
        MERGE (c)-[:PARTNERS_WITH]->(partnership)
        RETURN count(DISTINCT partnership) as count
        """
        
        partnerships_data = [
            {
                "id": str(uuid.uuid4()),
                "partner_name": p.partner_name,
                "partnership_type": p.partnership_type,
                "description": p.description
            }
            for p in partnerships
        ]
        
        result = session.run(query, page_id=page_id, partnerships=partnerships_data)
        count = result.single()["count"]
        return {"partnerships": count}
    
    def _load_mechanisms(self, session: Session, mechanisms: list, page_id: str) -> Dict[str, int]:
        """Load Mechanism nodes and MechanismCategory nodes (extracted from mechanisms list).
        
        Creates:
        - Mechanism nodes (by name)
        - MechanismCategory nodes (by category)
        - Relationships: (Mechanism)-[:IN_CATEGORY]->(MechanismCategory)
        - Provenance: (Mechanism)-[:EXTRACTED_FROM]->(Page)
        
        Note: TARGETS relationship to Target is created in _load_molecule_has_mechanism
        """
        if not mechanisms:
            return {"mechanisms": 0, "mechanism_categories": 0}
        
        query = """
        MATCH (p:Page {id: $page_id})
        UNWIND $mechanisms as mech
        MERGE (m:Mechanism {name: mech.mechanism_name})
        MERGE (m)-[:EXTRACTED_FROM]->(p)
        WITH m, mech
        MERGE (mc:MechanismCategory {name: mech.mechanism_category})
        MERGE (m)-[:IN_CATEGORY]->(mc)
        RETURN count(DISTINCT m) as mechanism_count, count(DISTINCT mc) as category_count
        """
        
        mechanisms_data = [
            {
                "mechanism_name": m.mechanism_name,
                "mechanism_category": m.mechanism_category,
                "target_name": m.target_name
            }
            for m in mechanisms
        ]
        
        result = session.run(query, page_id=page_id, mechanisms=mechanisms_data)
        record = result.single()
        return {
            "mechanisms": record["mechanism_count"],
            "mechanism_categories": record["category_count"]
        }
    
    def _load_molecule_has_mechanism(self, session: Session, relationships: list) -> Dict[str, int]:
        """Load Molecule HAS_MECHANISM relationships (from molecule_has_mechanism list)."""
        if not relationships:
            return {"molecule_has_mechanism": 0}
        
        query = """
        UNWIND $relationships as rel
        MATCH (m:Molecule)
        WHERE m.name = rel.molecule_name OR m.internalCode = rel.molecule_name
        MATCH (mech:Mechanism {name: rel.mechanism_name})
        MATCH (t:Target {name: rel.target_name})
        MERGE (m)-[:HAS_MECHANISM]->(mech)
        MERGE (mech)-[:TARGETS]->(t)
        RETURN count(*) as count
        """
        
        rels_data = [
            {
                "molecule_name": r.molecule_name,
                "mechanism_name": r.mechanism_name,
                "target_name": r.target_name
            }
            for r in relationships
        ]
        
        result = session.run(query, relationships=rels_data)
        count = result.single()["count"]
        return {"molecule_has_mechanism": count}
    
    def _load_molecule_treats_indication(self, session: Session, relationships: list) -> Dict[str, int]:
        """Load Molecule TREATS Indication relationships."""
        if not relationships:
            return {"molecule_treats_indication": 0}
        
        query = """
        UNWIND $relationships as rel
        MATCH (m:Molecule)
        WHERE m.name = rel.molecule_name OR m.internalCode = rel.molecule_name OR m.brandName = rel.molecule_name
        MATCH (i:Indication)
        WHERE i.description CONTAINS rel.indication_description OR rel.indication_description CONTAINS i.description
        MERGE (m)-[:TREATS]->(i)
        RETURN count(*) as count
        """
        
        rels_data = [
            {
                "molecule_name": r.molecule_name,
                "indication_description": r.indication_description
            }
            for r in relationships
        ]
        
        result = session.run(query, relationships=rels_data)
        count = result.single()["count"]
        return {"molecule_treats_indication": count}
    
    def _load_molecule_in_trial(self, session: Session, relationships: list) -> Dict[str, int]:
        """Load Molecule IN_TRIAL ClinicalTrial relationships."""
        if not relationships:
            return {"molecule_in_trial": 0}
        
        query = """
        UNWIND $relationships as rel
        MATCH (m:Molecule)
        WHERE m.name = rel.molecule_name OR m.internalCode = rel.molecule_name OR m.brandName = rel.molecule_name
        MATCH (ct:ClinicalTrial)
        WHERE ct.nctId = rel.trial_identifier 
           OR ct.studyName = rel.trial_identifier 
           OR ct.id = rel.trial_identifier
           OR ct.studyName CONTAINS rel.trial_identifier
           OR rel.trial_identifier CONTAINS ct.studyName
        MERGE (m)-[:IN_TRIAL]->(ct)
        RETURN count(*) as count
        """
        
        rels_data = [
            {
                "molecule_name": r.molecule_name,
                "trial_identifier": r.trial_identifier
            }
            for r in relationships
        ]
        
        result = session.run(query, relationships=rels_data)
        count = result.single()["count"]
        return {"molecule_in_trial": count}
    
    def _load_combination_includes_molecule(self, session: Session, relationships: list) -> Dict[str, int]:
        """Load Combination INCLUDES Molecule relationships."""
        if not relationships:
            return {"combination_includes_molecule": 0}
        
        query = """
        UNWIND $relationships as rel
        MATCH (c:Combination {name: rel.combination_name})
        MATCH (m:Molecule {name: rel.molecule_name})
        MERGE (c)-[r:INCLUDES]->(m)
        ON CREATE SET r.role = rel.role
        RETURN count(*) as count
        """
        
        rels_data = [
            {
                "combination_name": r.combination_name,
                "molecule_name": r.molecule_name,
                "role": r.role
            }
            for r in relationships
        ]
        
        result = session.run(query, relationships=rels_data)
        count = result.single()["count"]
        return {"combination_includes_molecule": count}
    
    def _load_partnership_for_molecule(self, session: Session, relationships: list) -> Dict[str, int]:
        """Load Partnership FOR_MOLECULE relationships."""
        if not relationships:
            return {"partnership_for_molecule": 0}
        
        query = """
        UNWIND $relationships as rel
        MATCH (p:Partnership {partnerName: rel.partner_name})
        MATCH (m:Molecule {name: rel.molecule_name})
        MERGE (p)-[:FOR_MOLECULE]->(m)
        RETURN count(*) as count
        """
        
        rels_data = [
            {
                "partner_name": r.partner_name,
                "molecule_name": r.molecule_name
            }
            for r in relationships
        ]
        
        result = session.run(query, relationships=rels_data)
        count = result.single()["count"]
        return {"partnership_for_molecule": count}

