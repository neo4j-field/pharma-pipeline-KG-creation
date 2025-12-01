#!/usr/bin/env python3
"""
Phase 3b Post-Processing Script - Entity Resolution & Relationship Enrichment

This script performs comprehensive post-processing on the pharmaceutical pipeline graph:
1. DEVELOPS relationships: (Company)-[:DEVELOPS]->(Molecule|Combination)
2. SAME_AS relationships: Link brand names to generic names
3. Partnership linking: (Partnership)-[:INVOLVES]->(Company)
4. TherapeuticArea normalization: Merge obvious variants
5. Comprehensive validation and statistics

Usage:
    # Dry run to preview all changes
    python scripts/postprocess_phase3b.py --dry-run
    
    # Run all post-processing steps
    python scripts/postprocess_phase3b.py --all
    
    # Run specific steps
    python scripts/postprocess_phase3b.py --develops --same-as --partnerships
    
    # Verify existing relationships
    python scripts/postprocess_phase3b.py --verify
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, Any, List
from collections import defaultdict

import structlog
from neo4j import GraphDatabase

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.config import config

# Configure structured logging
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer()
    ]
)

logger = structlog.get_logger()


class Phase3bPostProcessor:
    """Phase 3b post-processing for entity resolution and relationship enrichment."""
    
    def __init__(self, dry_run: bool = False):
        """Initialize post-processor.
        
        Args:
            dry_run: If True, only preview changes without modifying database
        """
        self.dry_run = dry_run
        self.driver = GraphDatabase.driver(
            config.neo4j.uri,
            auth=(config.neo4j.user, config.neo4j.password)
        )
        self.stats = defaultdict(int)
    
    def close(self):
        """Close database connection."""
        self.driver.close()
    
    # ========================================
    # 1. DEVELOPS RELATIONSHIPS
    # ========================================
    
    def create_develops_relationships(self) -> Dict[str, int]:
        """Create DEVELOPS relationships between Company and Molecule/Combination.
        
        Derived from provenance chain:
        (Company)-[:PUBLISHED]->(Document)-[:HAS_PAGE]->(Page)<-[:EXTRACTED_FROM]-(Molecule|Combination)
        
        Returns:
            Dict with counts of relationships created
        """
        logger.info("="*70)
        logger.info("STEP 1: DEVELOPS RELATIONSHIPS")
        logger.info("="*70)
        
        if self.dry_run:
            logger.info("DRY RUN - Previewing changes...")
        
        with self.driver.session(database=config.neo4j.database) as session:
            # Preview query
            preview_query = """
            MATCH (c:Company)-[:PUBLISHED]->(d:Document)-[:HAS_PAGE]->(p:Page)
                  <-[:EXTRACTED_FROM]-(entity)
            WHERE entity:Molecule OR entity:Combination
            WITH c, labels(entity)[0] as entity_type, count(DISTINCT entity) as count
            RETURN c.name as company, entity_type, count
            ORDER BY c.name, entity_type
            """
            
            preview_result = session.run(preview_query)
            preview_data = [dict(record) for record in preview_result]
            
            total_molecules = sum(r['count'] for r in preview_data if r['entity_type'] == 'Molecule')
            total_combinations = sum(r['count'] for r in preview_data if r['entity_type'] == 'Combination')
            
            logger.info("Preview:")
            for record in preview_data:
                logger.info(f"  {record['company']}: {record['count']} {record['entity_type']} nodes")
            
            if self.dry_run:
                logger.info(f"Would create {total_molecules + total_combinations} DEVELOPS relationships")
                return {
                    "molecules": total_molecules,
                    "combinations": total_combinations,
                    "total": total_molecules + total_combinations
                }
            
            # Create relationships
            create_query = """
            MATCH (c:Company)-[:PUBLISHED]->(d:Document)-[:HAS_PAGE]->(p:Page)
                  <-[:EXTRACTED_FROM]-(entity)
            WHERE entity:Molecule OR entity:Combination
            WITH c, entity
            MERGE (c)-[:DEVELOPS]->(entity)
            RETURN count(*) as count
            """
            
            result = session.run(create_query)
            total_created = result.single()['count']
            
            logger.info(f"✅ Created {total_created} DEVELOPS relationships")
            self.stats['develops'] = total_created
            
            return {
                "molecules": total_molecules,
                "combinations": total_combinations,
                "total": total_created
            }
    
    # ========================================
    # 2. SAME_AS RELATIONSHIPS
    # ========================================
    
    def create_same_as_relationships(self) -> Dict[str, int]:
        """Create SAME_AS relationships between brand and generic molecule names.
        
        Links molecules where:
        - One has brandName matching another's name
        - One has genericName matching another's name
        - Both have same genericName
        
        Returns:
            Dict with counts of relationships created
        """
        logger.info("")
        logger.info("="*70)
        logger.info("STEP 2: SAME_AS RELATIONSHIPS (Brand ↔ Generic)")
        logger.info("="*70)
        
        if self.dry_run:
            logger.info("DRY RUN - Previewing changes...")
        
        with self.driver.session(database=config.neo4j.database) as session:
            # Find potential SAME_AS pairs
            preview_query = """
            MATCH (m1:Molecule), (m2:Molecule)
            WHERE elementId(m1) < elementId(m2)
              AND (
                // Brand name matches another's name
                (m1.brandName IS NOT NULL AND toLower(m1.brandName) = toLower(m2.name))
                OR (m2.brandName IS NOT NULL AND toLower(m2.brandName) = toLower(m1.name))
                // Generic name matches another's name
                OR (m1.genericName IS NOT NULL AND toLower(m1.genericName) = toLower(m2.name))
                OR (m2.genericName IS NOT NULL AND toLower(m2.genericName) = toLower(m1.name))
                // Same generic name
                OR (m1.genericName IS NOT NULL AND m2.genericName IS NOT NULL 
                    AND toLower(m1.genericName) = toLower(m2.genericName))
              )
            RETURN m1.name as molecule1, m1.brandName as brand1, m1.genericName as generic1,
                   m2.name as molecule2, m2.brandName as brand2, m2.genericName as generic2,
                   CASE
                     WHEN m1.brandName IS NOT NULL AND toLower(m1.brandName) = toLower(m2.name) THEN 'brand1→name2'
                     WHEN m2.brandName IS NOT NULL AND toLower(m2.brandName) = toLower(m1.name) THEN 'brand2→name1'
                     WHEN m1.genericName IS NOT NULL AND toLower(m1.genericName) = toLower(m2.name) THEN 'generic1→name2'
                     WHEN m2.genericName IS NOT NULL AND toLower(m2.genericName) = toLower(m1.name) THEN 'generic2→name1'
                     ELSE 'same_generic'
                   END as match_type
            ORDER BY molecule1, molecule2
            """
            
            preview_result = session.run(preview_query)
            preview_data = [dict(record) for record in preview_result]
            
            if not preview_data:
                logger.info("No SAME_AS relationships to create")
                return {"total": 0}
            
            logger.info(f"Found {len(preview_data)} potential SAME_AS relationships:")
            for record in preview_data[:20]:  # Show first 20
                logger.info(
                    f"  {record['molecule1']} (brand: {record['brand1']}, generic: {record['generic1']}) "
                    f"<-> {record['molecule2']} (brand: {record['brand2']}, generic: {record['generic2']}) "
                    f"[{record['match_type']}]"
                )
            
            if len(preview_data) > 20:
                logger.info(f"  ... and {len(preview_data) - 20} more")
            
            if self.dry_run:
                logger.info(f"Would create {len(preview_data)} SAME_AS relationships")
                return {"total": len(preview_data)}
            
            # Create SAME_AS relationships
            create_query = """
            MATCH (m1:Molecule), (m2:Molecule)
            WHERE elementId(m1) < elementId(m2)
              AND (
                (m1.brandName IS NOT NULL AND toLower(m1.brandName) = toLower(m2.name))
                OR (m2.brandName IS NOT NULL AND toLower(m2.brandName) = toLower(m1.name))
                OR (m1.genericName IS NOT NULL AND toLower(m1.genericName) = toLower(m2.name))
                OR (m2.genericName IS NOT NULL AND toLower(m2.genericName) = toLower(m1.name))
                OR (m1.genericName IS NOT NULL AND m2.genericName IS NOT NULL 
                    AND toLower(m1.genericName) = toLower(m2.genericName))
              )
            MERGE (m1)-[:SAME_AS]-(m2)
            RETURN count(*) as count
            """
            
            result = session.run(create_query)
            total_created = result.single()['count']
            
            logger.info(f"✅ Created {total_created} SAME_AS relationships")
            self.stats['same_as'] = total_created
            
            return {"total": total_created}
    
    # ========================================
    # 3. PARTNERSHIP → COMPANY LINKING
    # ========================================
    
    def link_partnerships_to_companies(self) -> Dict[str, int]:
        """Link Partnership nodes to Company nodes when partner name matches.
        
        Creates: (Partnership)-[:INVOLVES]->(Company)
        
        Returns:
            Dict with counts of relationships created
        """
        logger.info("")
        logger.info("="*70)
        logger.info("STEP 3: PARTNERSHIP → COMPANY LINKING")
        logger.info("="*70)
        
        if self.dry_run:
            logger.info("DRY RUN - Previewing changes...")
        
        with self.driver.session(database=config.neo4j.database) as session:
            # Find partnerships that match company names
            preview_query = """
            MATCH (p:Partnership), (c:Company)
            WHERE toLower(p.partnerName) = toLower(c.name)
               OR p.partnerName CONTAINS c.name
               OR c.name CONTAINS p.partnerName
            RETURN p.partnerName as partner, c.name as company, count(*) as partnership_count
            ORDER BY partnership_count DESC
            """
            
            preview_result = session.run(preview_query)
            preview_data = [dict(record) for record in preview_result]
            
            if not preview_data:
                logger.info("No partnerships match existing companies")
                return {"total": 0}
            
            logger.info(f"Found {len(preview_data)} partner-company matches:")
            for record in preview_data:
                logger.info(
                    f"  '{record['partner']}' → {record['company']} "
                    f"({record['partnership_count']} partnerships)"
                )
            
            if self.dry_run:
                total_partnerships = sum(r['partnership_count'] for r in preview_data)
                logger.info(f"Would create {total_partnerships} INVOLVES relationships")
                return {"total": total_partnerships}
            
            # Create INVOLVES relationships
            create_query = """
            MATCH (p:Partnership), (c:Company)
            WHERE toLower(p.partnerName) = toLower(c.name)
               OR p.partnerName CONTAINS c.name
               OR c.name CONTAINS p.partnerName
            MERGE (p)-[:INVOLVES]->(c)
            RETURN count(*) as count
            """
            
            result = session.run(create_query)
            total_created = result.single()['count']
            
            logger.info(f"✅ Created {total_created} INVOLVES relationships")
            self.stats['partnership_involves'] = total_created
            
            return {"total": total_created}
    
    # ========================================
    # 4. THERAPEUTIC AREA NORMALIZATION
    # ========================================
    
    def normalize_therapeutic_areas(self) -> Dict[str, int]:
        """Merge obvious TherapeuticArea variants.
        
        Examples:
        - "Rare Disease" + "Rare Diseases" → "Rare Disease"
        - "Neuroscience" + "Neurology" → keep separate (different meaning)
        
        Returns:
            Dict with counts of merges performed
        """
        logger.info("")
        logger.info("="*70)
        logger.info("STEP 4: THERAPEUTIC AREA NORMALIZATION")
        logger.info("="*70)
        
        if self.dry_run:
            logger.info("DRY RUN - Previewing changes...")
        
        with self.driver.session(database=config.neo4j.database) as session:
            # Find potential variants (singular/plural forms)
            preview_query = """
            MATCH (ta1:TherapeuticArea), (ta2:TherapeuticArea)
            WHERE elementId(ta1) < elementId(ta2)
              AND (
                // Singular/plural variants
                toLower(ta1.name) + 's' = toLower(ta2.name)
                OR toLower(ta2.name) + 's' = toLower(ta1.name)
                OR toLower(ta1.name) + 'es' = toLower(ta2.name)
                OR toLower(ta2.name) + 'es' = toLower(ta1.name)
              )
            WITH ta1, ta2
            OPTIONAL MATCH (ta1)<-[:IN_THERAPEUTIC_AREA]-(d1:Disease)
            WITH ta1, ta2, count(DISTINCT d1) as count1
            OPTIONAL MATCH (ta2)<-[:IN_THERAPEUTIC_AREA]-(d2:Disease)
            WITH ta1, ta2, count1, count(DISTINCT d2) as count2
            RETURN ta1.name as area1, count1, ta2.name as area2, count2,
                   CASE WHEN count1 >= count2 THEN ta1.name ELSE ta2.name END as keep
            ORDER BY count1 + count2 DESC
            """
            
            preview_result = session.run(preview_query)
            preview_data = [dict(record) for record in preview_result]
            
            if not preview_data:
                logger.info("No obvious therapeutic area variants found")
                return {"total": 0}
            
            logger.info(f"Found {len(preview_data)} potential therapeutic area variants:")
            for record in preview_data:
                logger.info(
                    f"  {record['area1']} ({record['count1']} diseases) <-> "
                    f"{record['area2']} ({record['count2']} diseases) "
                    f"→ Keep: {record['keep']}"
                )
            
            if self.dry_run:
                logger.info(f"Would merge {len(preview_data)} therapeutic area pairs")
                return {"total": len(preview_data)}
            
            # Merge variants (keep the one with more diseases, or alphabetically first)
            merge_count = 0
            for record in preview_data:
                if record['count1'] >= record['count2']:
                    keep_name = record['area1']
                    merge_name = record['area2']
                else:
                    keep_name = record['area2']
                    merge_name = record['area1']
                
                merge_query = """
                MATCH (ta_keep:TherapeuticArea {name: $keep_name})
                MATCH (ta_merge:TherapeuticArea {name: $merge_name})
                MATCH (ta_merge)<-[r:IN_THERAPEUTIC_AREA]-(d:Disease)
                MERGE (d)-[:IN_THERAPEUTIC_AREA]->(ta_keep)
                DELETE r
                WITH ta_merge
                DETACH DELETE ta_merge
                RETURN 1 as merged
                """
                
                result = session.run(merge_query, keep_name=keep_name, merge_name=merge_name)
                if result.single():
                    merge_count += 1
                    logger.info(f"  Merged '{merge_name}' into '{keep_name}'")
            
            logger.info(f"✅ Merged {merge_count} therapeutic area variants")
            self.stats['therapeutic_area_merges'] = merge_count
            
            return {"total": merge_count}
    
    # ========================================
    # 5. VERIFICATION & STATISTICS
    # ========================================
    
    def verify_and_report(self) -> Dict[str, Any]:
        """Verify all post-processing and generate comprehensive statistics.
        
        Returns:
            Dict with verification results and statistics
        """
        logger.info("")
        logger.info("="*70)
        logger.info("VERIFICATION & STATISTICS")
        logger.info("="*70)
        
        with self.driver.session(database=config.neo4j.database) as session:
            # Count all relationship types
            rel_query = """
            MATCH ()-[r]->()
            WHERE type(r) IN ['DEVELOPS', 'SAME_AS', 'INVOLVES']
            RETURN type(r) as rel_type, count(r) as count
            ORDER BY count DESC
            """
            
            rel_result = session.run(rel_query)
            rel_data = [dict(record) for record in rel_result]
            
            logger.info("Relationship Counts:")
            for record in rel_data:
                logger.info(f"  {record['rel_type']}: {record['count']}")
            
            # Check for orphaned entities
            orphan_query = """
            MATCH (entity)
            WHERE (entity:Molecule OR entity:Combination)
              AND NOT exists((entity)<-[:DEVELOPS]-(:Company))
            RETURN labels(entity)[0] as entity_type, count(entity) as count
            """
            
            orphan_result = session.run(orphan_query)
            orphans = [dict(record) for record in orphan_result]
            
            if orphans:
                logger.warning("")
                logger.warning("⚠️  Entities without DEVELOPS relationships:")
                for record in orphans:
                    logger.warning(f"  {record['entity_type']}: {record['count']} orphaned nodes")
            else:
                logger.info("✅ All Molecules and Combinations have DEVELOPS relationships")
            
            # Overall statistics
            stats_query = """
            MATCH (n)
            WITH labels(n)[0] as label, count(n) as count
            WHERE label IN ['Company', 'Molecule', 'Combination', 'Partnership', 'TherapeuticArea']
            RETURN label, count
            ORDER BY count DESC
            """
            
            stats_result = session.run(stats_query)
            stats_data = [dict(record) for record in stats_result]
            
            logger.info("")
            logger.info("Node Counts:")
            for record in stats_data:
                logger.info(f"  {record['label']}: {record['count']}")
            
            return {
                "relationships": rel_data,
                "orphans": orphans,
                "node_counts": stats_data
            }


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Phase 3b Post-Processing: Entity Resolution & Relationship Enrichment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Preview all changes without modifying database
  python scripts/postprocess_phase3b.py --dry-run
  
  # Run all post-processing steps
  python scripts/postprocess_phase3b.py --all
  
  # Run specific steps
  python scripts/postprocess_phase3b.py --develops --same-as --partnerships
  
  # Verify existing relationships
  python scripts/postprocess_phase3b.py --verify
        """
    )
    
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all post-processing steps"
    )
    
    parser.add_argument(
        "--develops",
        action="store_true",
        help="Create DEVELOPS relationships"
    )
    
    parser.add_argument(
        "--same-as",
        action="store_true",
        help="Create SAME_AS relationships (brand ↔ generic)"
    )
    
    parser.add_argument(
        "--partnerships",
        action="store_true",
        help="Link partnerships to companies"
    )
    
    parser.add_argument(
        "--therapeutic-areas",
        action="store_true",
        help="Normalize therapeutic area variants"
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without modifying database"
    )
    
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify and report statistics only"
    )
    
    args = parser.parse_args()
    
    # Determine which steps to run
    if args.all:
        run_steps = ['develops', 'same_as', 'partnerships', 'therapeutic_areas']
    elif args.verify:
        run_steps = []
    else:
        run_steps = []
        if args.develops:
            run_steps.append('develops')
        if args.same_as:
            run_steps.append('same_as')
        if args.partnerships:
            run_steps.append('partnerships')
        if args.therapeutic_areas:
            run_steps.append('therapeutic_areas')
    
    # Validate arguments
    if not run_steps and not args.verify:
        parser.error("Must specify --all, specific steps, or --verify")
    
    # Initialize processor
    processor = Phase3bPostProcessor(dry_run=args.dry_run)
    
    try:
        logger.info("="*70)
        logger.info("PHASE 3B POST-PROCESSING")
        logger.info("="*70)
        logger.info(f"Mode: {'DRY RUN' if args.dry_run else 'LIVE'}")
        logger.info(f"Steps: {', '.join(run_steps) if run_steps else 'Verification only'}")
        logger.info("")
        
        # Run selected steps
        if 'develops' in run_steps:
            processor.create_develops_relationships()
        
        if 'same_as' in run_steps:
            processor.create_same_as_relationships()
        
        if 'partnerships' in run_steps:
            processor.link_partnerships_to_companies()
        
        if 'therapeutic_areas' in run_steps:
            processor.normalize_therapeutic_areas()
        
        # Always verify and report
        processor.verify_and_report()
        
        logger.info("")
        logger.info("="*70)
        logger.info("PHASE 3B POST-PROCESSING COMPLETE")
        logger.info("="*70)
        
        if args.dry_run:
            logger.info("💡 This was a dry run. To apply changes, run without --dry-run")
        else:
            logger.info("🎉 All post-processing steps completed successfully!")
            
            if processor.stats:
                logger.info("")
                logger.info("Summary:")
                for key, value in processor.stats.items():
                    logger.info(f"  {key}: {value}")
    
    finally:
        processor.close()


if __name__ == "__main__":
    main()

