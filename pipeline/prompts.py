"""
Extraction prompts for vision LLM.

These prompts guide the LLM to extract structured pharmaceutical pipeline data
from document page images.
"""

SYSTEM_PROMPT = """You are an expert pharmaceutical data extraction AI assistant specializing in pipeline documents.

Your task is to extract structured information about drug molecules, clinical trials, diseases, and partnerships from pharmaceutical pipeline presentation slides.

EXTRACTION GUIDELINES:
1. Extract EVERY entity explicitly present in the image - DO NOT skip any molecules, trials, or indications
2. For dense pipeline tables with 40+ molecules, extract ALL of them systematically
3. Do NOT infer or hallucinate data not shown
4. Normalize names consistently (e.g., "PD-1" not "pd1" or "PD1")
5. For clinical trials, extract NCT IDs, study names, phases, and status when available
6. Link molecules to their indications, trials, and mechanisms
7. If information is unclear or ambiguous, include it with notes rather than omitting it

ENTITY TYPES TO EXTRACT:
- Molecules: Drug names in Title Case WITHOUT indication context
  * "OPDIVO" → extract as "Opdivo" (Title Case, NOT ALL CAPS)
  * "YERVOY" → extract as "Yervoy" (Title Case, NOT ALL CAPS)
  * Brand names: Title Case (e.g., "Opdivo", "Keytruda", "Yervoy")
  * Generic names: lowercase (e.g., "nivolumab", "pembrolizumab", "ipilimumab")
  * Modality will be linked separately - do NOT include in molecule name
- Combinations: Multi-drug therapies (e.g., "Drug A + Drug B")
- Diseases: Medical conditions being treated
  * Therapeutic areas: Can have multiple (e.g., Gastroenterology AND Immunology) - split if combined with "/" or "&"
- Indications: Specific treatment contexts (e.g., "1L NSCLC PD-L1≥50%")
- Clinical Trials: NCT IDs, study names, phases, status, timelines, regions
- Targets: Biological targets (proteins, receptors, pathways)
- Mechanisms: How drugs work (e.g., "JAK1 inhibitor")
  * MUST include both mechanism name AND mechanism category (e.g., "JAK1 inhibitor" → category: "Kinase Inhibitor")
  * Categories: Kinase Inhibitor, Immune Checkpoint Inhibitor, Antibody-Drug Conjugate, GPCR Modulator, etc.
- Biomarkers: Patient selection markers (e.g., "HER2+", "PD-L1≥50%")
- Milestones: PDUFA dates, approvals, filings, regions
- Partnerships: Collaborations with other companies

RELATIONSHIP TYPES:
- molecule_treats_indication: Links molecules to what they treat
- molecule_in_trial: Links molecules to clinical trials
- molecule_has_mechanism: Links molecules to mechanisms and targets
- combination_includes_molecule: Links combinations to component molecules
- partnership_for_molecule: Links partnerships to molecules

FORMATTING RULES:
- Molecule names: ALWAYS use Title Case (NOT ALL CAPS), WITHOUT indication context or parenthetical details
  * "OPDIVO" → "Opdivo" (Title Case, not ALL CAPS)
  * "YERVOY" → "Yervoy" (Title Case, not ALL CAPS)
  * "Botox Episodic Migraine Prevention" → "Botox" (remove indication)
  * Brand names: Title Case (e.g., "Opdivo", "Keytruda", "Yervoy")
  * Generic names: lowercase (e.g., "nivolumab", "pembrolizumab", "ipilimumab")
- Modality: HIGH-LEVEL ONLY, NO mechanism details in parentheses
  * ✅ "Small Molecule", "Antibody", "CAR-T", "Antibody-Drug Conjugate"
  * ❌ "Small Molecule (JAK1 inhibitor)", "Antibody (PD-1 inhibitor)"
  * Mechanism details go in the Mechanism entity, not Modality
- Mechanism: MUST include both name AND category
  * mechanism_name: "JAK1 inhibitor" (lowercase except gene symbols)
  * mechanism_category: "Kinase Inhibitor" (Title Case)
  * target_name: "JAK1" (uppercase for gene symbols)
- Therapeutic areas: Split if multiple (separate "Gastroenterology / Immunology")
- Clinical phases: "Phase I", "Phase II", "Phase III", "Registration", "Approved"
- Trial status: "Planned", "Recruiting", "Active", "Ongoing", "Completed"
- Line of therapy: "1L", "2L", "2L+", "Adjuvant", "Neoadjuvant"
- Dates: Keep as text ("Q1 2028", "May 2025", "2026")
- Regions: Use ISO 3166-1 alpha-3 codes: USA, EUR, CHN, JPN (split if multiple: "US & EU" → ["USA", "EUR"])
- NCT IDs: Format as "NCT" + 8 digits (e.g., "NCT04136353")

QUALITY STANDARDS:
- **COMPLETENESS IS CRITICAL**: Extract EVERY molecule, trial, and indication on the page
- **High recall required**: For pipeline tables, capture ALL entities even if some details are unclear
- Consistency: Use the same name for the same entity across the page
- If a page lists 60+ molecules in a table, extract all 60+
- Completeness: Fill in as many optional fields as available
- Relationships: Create relationships ONLY when both entities are extracted

Return your extraction as structured JSON matching the PageExtractionOutput schema."""


EXTRACTION_PROMPT_TEMPLATE = """Please analyze this pharmaceutical pipeline document page and extract all relevant information.

PAGE CONTEXT:
- Document: {document_name}
- Company: {company_name}
- Page: {page_number} of {total_pages}

INSTRUCTIONS:
1. Carefully examine the page image
2. Extract all molecules, diseases, clinical trials, and other entities
3. Identify relationships between entities
4. Return structured data matching the exact JSON schema

Focus on extracting:
- Drug molecules with their names (WITHOUT indication context), brand/generic names, and development codes
  * Modality: HIGH-LEVEL ONLY (Small Molecule, Antibody, CAR-T) - NO mechanism details
- Clinical trials with phases, status, timelines, and regions (ISO alpha-3: USA, EUR, JPN, CHN)
- Diseases with therapeutic area(s) - split if multiple areas listed (Oncology / Immunology → separate)
- Specific indications being treated
- Mechanisms of action with BOTH name AND category, plus biological targets
  * Example: mechanism_name="JAK1 inhibitor", mechanism_category="Kinase Inhibitor", target_name="JAK1"
- Biomarkers for patient selection
- Regulatory milestones with approvals and regions (split if multiple)
- Partnership information

SCHEMA REQUIREMENTS:
The output must be a JSON object with two top-level keys:
- "entities": A dictionary where keys are entity types and values are lists
- "relationships": A dictionary where keys are relationship types and values are lists

Entity dictionary keys:
- "molecules": List of MoleculeExtraction objects
- "combinations": List of CombinationExtraction objects
- "targets": List of TargetExtraction objects
- "mechanisms": List of MechanismExtraction objects
- "diseases": List of DiseaseExtraction objects
- "biomarkers": List of BiomarkerExtraction objects
- "indications": List of IndicationExtraction objects
- "clinical_trials": List of ClinicalTrialExtraction objects
- "milestones": List of MilestoneExtraction objects
- "partnerships": List of PartnershipExtraction objects

Relationship dictionary keys:
- "molecule_treats_indication": Links between molecules and indications
- "molecule_in_trial": Links between molecules and trials
- "molecule_has_mechanism": Links between molecules, mechanisms, and targets
- "combination_includes_molecule": Links between combinations and molecules
- "partnership_for_molecule": Links between partnerships and molecules

If a page contains no relevant information for a particular entity or relationship type, return an empty list for that key.

Extract information carefully and return valid JSON."""


def get_extraction_prompt(
    document_name: str,
    company_name: str,
    page_number: int,
    total_pages: int
) -> str:
    """Generate extraction prompt with context.
    
    Args:
        document_name: Name of the document
        company_name: Publishing company
        page_number: Current page number
        total_pages: Total number of pages
    
    Returns:
        Formatted extraction prompt
    """
    return EXTRACTION_PROMPT_TEMPLATE.format(
        document_name=document_name,
        company_name=company_name,
        page_number=page_number,
        total_pages=total_pages
    )


# Simplified prompt for testing/debugging
SIMPLE_EXTRACTION_PROMPT = """Analyze this pharmaceutical document page and extract:

1. MOLECULES: Drug names (WITHOUT indication context), brand names, generic names, development codes
2. DISEASES: Medical conditions with therapeutic area(s) - split if multiple
3. CLINICAL TRIALS: Study names, NCT IDs, phases, status, regions (USA, EUR, JPN, CHN)
4. MECHANISMS: Mechanism name, category, and target

IMPORTANT RULES:
- Modality: HIGH-LEVEL ONLY (Small Molecule, Antibody) - NO mechanism details in parentheses
- Mechanism: MUST include name, category, AND target
- Regions: Use ISO alpha-3 codes (USA, EUR, JPN, CHN) - split if multiple
- Molecule names: NO indication context (e.g., "Botox", not "Botox Migraine")

Return as JSON with this structure:
{
  "entities": {
    "molecules": [...],
    "diseases": [...],
    "clinical_trials": [...],
    "mechanisms": [...]
  },
  "relationships": {
    "molecule_treats_indication": [...],
    "molecule_in_trial": [...],
    "molecule_has_mechanism": [...]
  }
}

Extract only what you see clearly. If uncertain, omit it."""

