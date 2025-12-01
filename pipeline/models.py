"""
Pydantic models for structured entity extraction from pharmaceutical documents.

These models define the schema for LLM extraction with:
- Clear documentation and examples
- Field validation and data normalization
- Type safety and default values
"""

from datetime import date
from typing import List, Optional, Dict, Any, Union
from enum import Enum

from pydantic import BaseModel, Field, field_validator, ConfigDict
import re


# ============================================
# ENUMS for controlled vocabularies
# ============================================

class ClinicalPhase(str, Enum):
    """Clinical trial phases."""
    PRECLINICAL = "Preclinical"
    PHASE_I = "Phase I"
    PHASE_I_II = "Phase I/II"
    PHASE_II = "Phase II"
    PHASE_II_III = "Phase II/III"
    PHASE_III = "Phase III"
    REGISTRATION = "Registration"
    SUBMITTED = "Submitted"
    APPROVED = "Approved"


class TrialStatus(str, Enum):
    """Clinical trial status."""
    PLANNED = "Planned"
    RECRUITING = "Recruiting"
    ACTIVE = "Active"
    ONGOING = "Ongoing"
    COMPLETED = "Completed"
    DISCONTINUED = "Discontinued"


class LineOfTherapy(str, Enum):
    """Line of therapy for indication."""
    FIRST_LINE = "1L"
    SECOND_LINE = "2L"
    SECOND_LINE_PLUS = "2L+"
    THIRD_LINE = "3L"
    THIRD_LINE_PLUS = "3L+"
    ADJUVANT = "Adjuvant"
    NEOADJUVANT = "Neoadjuvant"
    MAINTENANCE = "Maintenance"
    UNKNOWN = "Unknown"


# ============================================
# BASE ENTITY MODELS
# ============================================

class MoleculeExtraction(BaseModel):
    """A drug molecule or therapeutic agent.
    
    Examples:
        - Darolutamide (small molecule)
        - Opdivo (nivolumab, antibody)
        - CAR T cell therapy
    
    Attributes:
        name: Primary name used in document (required)
        generic_name: INN or generic name (optional)
        brand_name: Commercial brand name (optional)
        internal_code: Company development code like "BMS-986413" (optional)
    
    NOTE: Modality is NO LONGER a property - use HAS_MODALITY relationship to link to Modality node
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "name": "Darolutamide",
                    "generic_name": "darolutamide",
                    "brand_name": "Nubeqa",
                    "internal_code": "BAY 1841788"
                }
            ]
        }
    )
    
    name: str = Field(
        ...,
        description="Primary molecule name WITHOUT indication context (e.g., 'Botox', not 'Botox Migraine Prevention')",
        min_length=2
    )
    generic_name: Optional[str] = Field(
        default=None,
        description="Generic/INN name if different from primary name (lowercase preferred)"
    )
    brand_name: Optional[str] = Field(
        default=None,
        description="Commercial brand name (Title Case preferred)"
    )
    internal_code: Optional[str] = Field(
        default=None,
        description="Company development code (e.g., BMS-986413, BAY-1841788)"
    )
    modality_name: Optional[str] = Field(
        default=None,
        description="Drug modality (HIGH-LEVEL ONLY): Small Molecule, Antibody, CAR-T, Antibody-Drug Conjugate, etc. NO mechanism details."
    )
    
    @field_validator('name')
    @classmethod
    def normalize_name(cls, v: str) -> str:
        """Normalize molecule names: Title Case for all drug names."""
        v = v.strip()
        # Remove multiple spaces
        v = re.sub(r'\s+', ' ', v)
        # Remove indication context in parentheses or after dash
        v = re.sub(r'\s*\([^)]*\)\s*$', '', v)  # "Botox (Migraine)" → "Botox"
        
        # Always use Title Case for drug names (e.g., "OPDIVO" → "Opdivo", "yervoy" → "Yervoy")
        # Exception: Keep short acronyms/codes uppercase (≤4 chars, like "NCT", "USA")
        if len(v) <= 4 and v.isupper():
            return v  # Keep short acronyms like "NCT", "USA"
        
        return v.title()
    
    @field_validator('generic_name')
    @classmethod
    def normalize_generic_name(cls, v: Optional[str]) -> Optional[str]:
        """Normalize generic names: lowercase."""
        if v is None:
            return None
        v = v.strip()
        v = re.sub(r'\s+', ' ', v)
        return v.lower() if v else None
    
    @field_validator('brand_name')
    @classmethod
    def normalize_brand_name(cls, v: Optional[str]) -> Optional[str]:
        """Normalize brand names: Title Case (e.g., 'OPDIVO' → 'Opdivo')."""
        if v is None:
            return None
        v = v.strip()
        v = re.sub(r'\s+', ' ', v)
        
        # Always use Title Case for brand names
        # Exception: Keep very short acronyms uppercase (≤4 chars)
        if len(v) <= 4 and v.isupper():
            return v  # Keep short acronyms
        
        return v.title() if v else None


class CombinationExtraction(BaseModel):
    """A combination therapy involving multiple molecules.
    
    Examples:
        - Opdivo + Yervoy (dual checkpoint inhibition)
        - Keytruda + chemotherapy
    
    Attributes:
        name: Combination name (e.g., "Opdivo + Yervoy")
        description: Description of the combination rationale
        molecule_names: List of individual molecule names in the combination
        molecule_roles: Optional roles for each molecule (e.g., "PD-1 inhibitor")
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "name": "Opdivo + Yervoy",
                    "description": "Dual immune checkpoint inhibition",
                    "molecule_names": ["Opdivo", "Yervoy"],
                    "molecule_roles": ["PD-1 inhibitor", "CTLA-4 inhibitor"]
                }
            ]
        }
    )
    
    name: str = Field(
        ...,
        description="Combination name (often molecule1 + molecule2)",
        min_length=3
    )
    description: Optional[str] = Field(
        default=None,
        description="Description of combination rationale or mechanism"
    )
    molecule_names: List[str] = Field(
        ...,
        description="List of individual molecule names in this combination",
        min_length=2
    )
    molecule_roles: Optional[List[str]] = Field(
        default=None,
        description="Optional role of each molecule (same length as molecule_names)"
    )
    
    @field_validator('name')
    @classmethod
    def normalize_combination_name(cls, v: str) -> str:
        """Normalize combination names."""
        v = v.strip()
        # Standardize separators: "+" with spaces
        v = re.sub(r'\s*[+/]\s*', ' + ', v)
        return v


class TargetExtraction(BaseModel):
    """A biological target (protein, receptor, pathway).
    
    Examples:
        - PD-1
        - JAK1
        - HER2
        - VEGF
    
    Attributes:
        name: Target name (required)
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"name": "PD-1"},
                {"name": "JAK1"},
                {"name": "Androgen Receptor"}
            ]
        }
    )
    
    name: str = Field(
        ...,
        description="Target name (protein, receptor, pathway)",
        min_length=2
    )
    
    @field_validator('name')
    @classmethod
    def normalize_target(cls, v: str) -> str:
        """Normalize target names: uppercase for gene symbols, Title Case for full names."""
        v = v.strip()
        
        # Common abbreviations: pd-1 → PD-1
        v = re.sub(r'\bpd-?1\b', 'PD-1', v, flags=re.IGNORECASE)
        v = re.sub(r'\bpd-?l1\b', 'PD-L1', v, flags=re.IGNORECASE)
        v = re.sub(r'\bctla-?4\b', 'CTLA-4', v, flags=re.IGNORECASE)
        
        # Gene symbols: uppercase (e.g., JAK1, HER2, VEGF, MTBR-TAU)
        if re.match(r'^[A-Z][A-Z0-9-]*\d*$', v, re.IGNORECASE):
            return v.upper()
        
        # Full names: Title Case (e.g., "Androgen Receptor")
        return v.title()


class MechanismExtraction(BaseModel):
    """A mechanism of action linking molecule/combination to target.
    
    Examples:
        - JAK1 inhibitor
        - PD-1 antagonist
        - VEGF inhibitor
    
    Attributes:
        mechanism_name: Mechanism name (required)
        mechanism_category: Category like "Kinase Inhibitor" (required)
        target_name: Target this mechanism acts on (required)
    
    NOTE: target_name is used to create TARGETS relationship to Target node, not stored as property
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "mechanism_name": "JAK1 inhibitor",
                    "mechanism_category": "Kinase Inhibitor",
                    "target_name": "JAK1"
                },
                {
                    "mechanism_name": "PD-1 antagonist",
                    "mechanism_category": "Immune Checkpoint Inhibitor",
                    "target_name": "PD-1"
                }
            ]
        }
    )
    
    mechanism_name: str = Field(
        ...,
        description="Mechanism name (e.g., 'JAK1 inhibitor', 'PD-1 antagonist')",
        min_length=3
    )
    mechanism_category: str = Field(
        ...,
        description="Mechanism category: Kinase Inhibitor, Immune Checkpoint Inhibitor, Antibody-Drug Conjugate, etc.",
        min_length=3
    )
    target_name: str = Field(
        ...,
        description="Name of the biological target",
        min_length=2
    )
    
    @field_validator('mechanism_name')
    @classmethod
    def normalize_mechanism_name(cls, v: str) -> str:
        """Normalize mechanism names: lowercase except for gene symbols."""
        v = v.strip()
        # Split into words
        words = v.split()
        normalized = []
        for word in words:
            # Keep uppercase if it's a gene symbol (all caps, short)
            if word.isupper() and len(word) <= 6:
                normalized.append(word)
            else:
                normalized.append(word.lower())
        return ' '.join(normalized)
    
    @field_validator('mechanism_category')
    @classmethod
    def normalize_mechanism_category(cls, v: str) -> str:
        """Normalize mechanism category: Title Case."""
        v = v.strip()
        return v.title()


class DiseaseExtraction(BaseModel):
    """A disease or medical condition.
    
    Examples:
        - Non-Small Cell Lung Cancer
        - Rheumatoid Arthritis
        - Prostate Cancer
    
    Attributes:
        name: Disease name (required)
        therapeutic_areas: List of therapeutic areas (optional, can be multiple)
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "name": "Non-Small Cell Lung Cancer",
                    "therapeutic_areas": ["Oncology"]
                },
                {
                    "name": "Rheumatoid Arthritis",
                    "therapeutic_areas": ["Immunology", "Rheumatology"]
                }
            ]
        }
    )
    
    name: str = Field(
        ...,
        description="Disease name",
        min_length=3
    )
    therapeutic_areas: Optional[List[str]] = Field(
        default=None,
        description="Therapeutic area(s) as written in document: Oncology, Immunology, Neuroscience, etc. Can be multiple."
    )
    
    @field_validator('name')
    @classmethod
    def normalize_disease(cls, v: str) -> str:
        """Normalize disease names: Title Case, expand abbreviations."""
        v = v.strip()
        # Standardize common abbreviations
        v = re.sub(r'\bNSCLC\b', 'Non-Small Cell Lung Cancer', v, flags=re.IGNORECASE)
        v = re.sub(r'\bSCLC\b', 'Small Cell Lung Cancer', v, flags=re.IGNORECASE)
        v = re.sub(r'\bmCRPC\b', 'Metastatic Castration-Resistant Prostate Cancer', v, flags=re.IGNORECASE)
        # Title Case (keep abbreviations uppercase)
        if v.isupper() and len(v) <= 10:
            return v
        return v.title()
    
    @field_validator('therapeutic_areas', mode='before')
    @classmethod
    def split_therapeutic_areas(cls, v: Optional[Union[str, List[str]]]) -> Optional[List[str]]:
        """Split multi-value therapeutic areas and normalize."""
        if v is None:
            return None
        
        # Convert single string to list
        if isinstance(v, str):
            v = [v]
        
        normalized = []
        for area in v:
            # Split on common delimiters: /, &, ,
            parts = re.split(r'[/&,]+', area)
            for part in parts:
                part = part.strip()
                # Remove trailing special chars like +
                part = part.rstrip('+')
                if part:
                    # Title Case
                    normalized.append(part.title())
        
        # Remove duplicates, preserve order
        seen = set()
        result = []
        for area in normalized:
            if area not in seen:
                seen.add(area)
                result.append(area)
        
        return result if result else None


class BiomarkerExtraction(BaseModel):
    """A biomarker for patient selection or stratification.
    
    Examples:
        - PD-L1≥50%
        - HER2-positive
        - KRAS G12C
    
    Attributes:
        name: Biomarker name (required)
        expression: Expression level or status (optional)
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"name": "PD-L1", "expression": "≥50%"},
                {"name": "HER2", "expression": "positive"},
                {"name": "KRAS G12C", "expression": "mutated"}
            ]
        }
    )
    
    name: str = Field(
        ...,
        description="Biomarker name",
        min_length=2
    )
    expression: Optional[str] = Field(
        default=None,
        description="Expression level or status (e.g., '≥50%', 'positive', 'mutated')"
    )


class IndicationExtraction(BaseModel):
    """A specific treatment indication with context.
    
    Examples:
        - First-line PD-L1≥50% metastatic NSCLC
        - Adjuvant high-risk prostate cancer
    
    Attributes:
        description: Full indication description (required)
        disease_name: Associated disease name (required)
        line_of_therapy: Line of therapy (optional)
        setting: Clinical setting like "metastatic", "adjuvant" (optional)
        biomarker_names: List of required biomarkers (optional)
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "description": "First-line PD-L1≥50% metastatic NSCLC",
                    "disease_name": "Non-Small Cell Lung Cancer",
                    "line_of_therapy": "1L",
                    "setting": "metastatic",
                    "biomarker_names": ["PD-L1"]
                }
            ]
        }
    )
    
    description: str = Field(
        ...,
        description="Full indication description",
        min_length=5
    )
    disease_name: str = Field(
        ...,
        description="Name of the disease being treated",
        min_length=3
    )
    line_of_therapy: Optional[str] = Field(
        default=None,
        description="Line of therapy: 1L, 2L, 2L+, Adjuvant, etc."
    )
    setting: Optional[str] = Field(
        default=None,
        description="Clinical setting: metastatic, advanced, early-stage, adjuvant, etc."
    )
    biomarker_names: Optional[List[str]] = Field(
        default=None,
        description="List of biomarker names required for this indication"
    )


class ClinicalTrialExtraction(BaseModel):
    """A clinical trial studying a molecule or combination.
    
    Examples:
        - CheckMate-77T (Phase III, NSCLC)
        - DASL-HiCaP (Phase III, Prostate Cancer)
    
    Attributes:
        nct_id: ClinicalTrials.gov NCT identifier (optional)
        study_name: Study acronym or name (optional, but at least one of nct_id or study_name required)
        phase: Clinical phase (optional)
        status: Trial status (optional)
        estimated_completion: Estimated completion date or quarter (optional)
        indication_description: Brief indication description (optional)
        regions: Geographic regions (optional)
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "nct_id": "NCT04136353",
                    "study_name": "DASL-HiCaP",
                    "phase": "Phase III",
                    "status": "Ongoing",
                    "estimated_completion": "Q1 2028",
                    "indication_description": "Adjuvant high-risk prostate cancer",
                    "regions": ["US", "EU"]
                }
            ]
        }
    )
    
    nct_id: Optional[str] = Field(
        default=None,
        description="NCT identifier (e.g., NCT04136353)"
    )
    study_name: Optional[str] = Field(
        default=None,
        description="Study acronym or name (e.g., CheckMate-77T, KEYNOTE-189)"
    )
    phase: Optional[str] = Field(
        default=None,
        description="Clinical phase: Phase I, Phase II, Phase III, Registration, etc."
    )
    status: Optional[str] = Field(
        default=None,
        description="Trial status: Planned, Recruiting, Active, Ongoing, Completed"
    )
    estimated_completion: Optional[str] = Field(
        default=None,
        description="Estimated completion (keep as text: 'Q1 2028', '2025', etc.)"
    )
    indication_description: Optional[str] = Field(
        default=None,
        description="Brief description of what indication this trial is for"
    )
    regions: Optional[List[str]] = Field(
        default=None,
        description="Geographic regions using ISO 3166-1 alpha-3 codes: USA, EUR, CHN, JPN, etc."
    )
    
    @field_validator('nct_id')
    @classmethod
    def validate_nct_id(cls, v: Optional[str]) -> Optional[str]:
        """Validate and normalize NCT IDs."""
        if v is None:
            return None
        v = v.strip().upper()
        # NCT format: NCT followed by 8 digits
        if not re.match(r'^NCT\d{8}$', v):
            # Try to extract if embedded in text
            match = re.search(r'NCT\d{8}', v, re.IGNORECASE)
            if match:
                v = match.group(0).upper()
        return v if v.startswith('NCT') else None
    
    @field_validator('regions', mode='before')
    @classmethod
    def normalize_regions(cls, v: Optional[Union[str, List[str]]]) -> Optional[List[str]]:
        """Split and normalize geographic regions to ISO 3166-1 alpha-3 codes."""
        if v is None:
            return None
        
        # Convert single string to list
        if isinstance(v, str):
            v = [v]
        
        normalized = []
        for region in v:
            # Split on common delimiters
            parts = re.split(r'[,&/]+', region)
            for part in parts:
                part = part.strip().upper()
                
                # Handle "Ex-US" special case
                if 'EX-US' in part or 'EX US' in part:
                    normalized.extend(['EUR', 'JPN', 'CHN'])
                    continue
                
                # Normalize to ISO 3166-1 alpha-3
                if part in ('US', 'U.S.', 'USA', 'UNITED STATES'):
                    normalized.append('USA')
                elif part in ('EU', 'EUR', 'EUROPE', 'EUROPEAN UNION'):
                    normalized.append('EUR')
                elif part in ('JP', 'JPN', 'JAPAN'):
                    normalized.append('JPN')
                elif part in ('CN', 'CHN', 'CHINA'):
                    normalized.append('CHN')
                elif part in ('GB', 'GBR', 'UK', 'UNITED KINGDOM'):
                    normalized.append('GBR')
                elif part in ('CA', 'CAN', 'CANADA'):
                    normalized.append('CAN')
                elif len(part) >= 2:
                    # Keep as is if already looks like a code
                    normalized.append(part)
        
        # Remove duplicates, preserve order
        seen = set()
        result = []
        for code in normalized:
            if code not in seen:
                seen.add(code)
                result.append(code)
        
        return result if result else None


class MilestoneExtraction(BaseModel):
    """A regulatory or development milestone.
    
    Examples:
        - PDUFA date: May 2025
        - FDA approval: June 2024
        - Filing planned: Q4 2025
    
    Attributes:
        milestone_type: Type of milestone (required)
        date_text: Date as text (required)
        status: Status like "Planned", "Achieved" (optional)
        region: Geographic region (optional)
        description: Additional context (optional)
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "milestone_type": "PDUFA",
                    "date_text": "May 2025",
                    "status": "Planned",
                    "region": "US",
                    "description": "PDUFA date for mHSPC indication"
                }
            ]
        }
    )
    
    milestone_type: str = Field(
        ...,
        description="Milestone type: PDUFA, Approval, Filing, Data Readout, Trial Start, etc.",
        min_length=3
    )
    date_text: str = Field(
        ...,
        description="Date as text: 'Q1 2028', 'May 2025', '2026', etc.",
        min_length=4
    )
    status: Optional[str] = Field(
        default=None,
        description="Status: Planned, Expected, Anticipated, Achieved, Completed"
    )
    regions: Optional[List[str]] = Field(
        default=None,
        description="Geographic region(s) using ISO 3166-1 alpha-3 codes: USA, EUR, CHN, JPN, etc."
    )
    description: Optional[str] = Field(
        default=None,
        description="Additional context about the milestone"
    )
    
    @field_validator('regions', mode='before')
    @classmethod
    def normalize_regions(cls, v: Optional[Union[str, List[str]]]) -> Optional[List[str]]:
        """Split and normalize geographic regions to ISO 3166-1 alpha-3 codes."""
        if v is None:
            return None
        
        # Convert single string to list
        if isinstance(v, str):
            v = [v]
        
        normalized = []
        for region in v:
            # Split on common delimiters
            parts = re.split(r'[,&/]+', region)
            for part in parts:
                part = part.strip().upper()
                
                # Handle "Ex-US" special case
                if 'EX-US' in part or 'EX US' in part:
                    normalized.extend(['EUR', 'JPN', 'CHN'])
                    continue
                
                # Normalize to ISO 3166-1 alpha-3
                if part in ('US', 'U.S.', 'USA', 'UNITED STATES'):
                    normalized.append('USA')
                elif part in ('EU', 'EUR', 'EUROPE', 'EUROPEAN UNION'):
                    normalized.append('EUR')
                elif part in ('JP', 'JPN', 'JAPAN'):
                    normalized.append('JPN')
                elif part in ('CN', 'CHN', 'CHINA'):
                    normalized.append('CHN')
                elif part in ('GB', 'GBR', 'UK', 'UNITED KINGDOM'):
                    normalized.append('GBR')
                elif part in ('CA', 'CAN', 'CANADA'):
                    normalized.append('CAN')
                elif len(part) >= 2:
                    # Keep as is if already looks like a code
                    normalized.append(part)
        
        # Remove duplicates, preserve order
        seen = set()
        result = []
        for code in normalized:
            if code not in seen:
                seen.add(code)
                result.append(code)
        
        return result if result else None


class PartnershipExtraction(BaseModel):
    """A partnership or collaboration between companies.
    
    Examples:
        - AbbVie partnering with Genmab on epcoritamab
        - Bristol Myers Squibb co-developing with Immatics
    
    Attributes:
        partner_name: Partner company name (required)
        partnership_type: Type like "co-development", "licensing" (optional)
        description: Description of the partnership (optional)
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "partner_name": "Genmab",
                    "partnership_type": "co-development",
                    "description": "Partnership for epcoritamab development"
                }
            ]
        }
    )
    
    partner_name: str = Field(
        ...,
        description="Partner company name",
        min_length=2
    )
    partnership_type: Optional[str] = Field(
        default=None,
        description="Partnership type: co-development, licensing, manufacturing, etc."
    )
    description: Optional[str] = Field(
        default=None,
        description="Description of partnership scope and objectives"
    )


# ============================================
# RELATIONSHIPS
# ============================================

class MoleculeTreatsIndication(BaseModel):
    """Molecule treating an indication."""
    molecule_name: str
    indication_description: str


class MoleculeInTrial(BaseModel):
    """Molecule in a clinical trial."""
    molecule_name: str
    trial_identifier: str  # NCT ID or study name


class MoleculeHasMechanism(BaseModel):
    """Molecule has a mechanism."""
    molecule_name: str
    mechanism_name: str
    target_name: str


class CombinationIncludesMolecule(BaseModel):
    """Combination includes a molecule."""
    combination_name: str
    molecule_name: str
    role: Optional[str] = None


class PartnershipForMolecule(BaseModel):
    """Partnership related to a molecule."""
    partner_name: str
    molecule_name: str


# ============================================
# PAGE EXTRACTION OUTPUT
# ============================================

class PageExtractionOutput(BaseModel):
    """Complete extraction output for a single page.
    
    This is the structured output from the vision LLM.
    Returns entities and relationships as separate dictionaries.
    
    Example:
        {
            "entities": {
                "molecules": [...],
                "diseases": [...],
                "clinical_trials": [...]
            },
            "relationships": {
                "molecule_treats_indication": [...],
                "molecule_in_trial": [...]
            }
        }
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "entities": {
                        "molecules": [
                            {"name": "Darolutamide", "brand_name": "Nubeqa", "internal_code": "BAY 1841788"}
                        ],
                        "diseases": [
                            {"name": "Prostate Cancer", "therapeutic_areas": ["Oncology"]}
                        ],
                        "clinical_trials": [
                            {"nct_id": "NCT04136353", "study_name": "DASL-HiCaP", "phase": "Phase III", "regions": ["USA", "EUR"]}
                        ]
                    },
                    "relationships": {
                        "molecule_treats_indication": [
                            {"molecule_name": "Darolutamide", "indication_description": "Adjuvant prostate cancer"}
                        ]
                    }
                }
            ]
        }
    )
    
    # Entity lists (simplified for structured output compatibility)
    molecules: List[MoleculeExtraction] = Field(
        default_factory=list,
        description="List of molecule entities extracted from the page"
    )
    combinations: List[CombinationExtraction] = Field(
        default_factory=list,
        description="List of combination therapy entities"
    )
    targets: List[TargetExtraction] = Field(
        default_factory=list,
        description="List of biological targets"
    )
    mechanisms: List[MechanismExtraction] = Field(
        default_factory=list,
        description="List of mechanisms of action"
    )
    diseases: List[DiseaseExtraction] = Field(
        default_factory=list,
        description="List of diseases"
    )
    biomarkers: List[BiomarkerExtraction] = Field(
        default_factory=list,
        description="List of biomarkers"
    )
    indications: List[IndicationExtraction] = Field(
        default_factory=list,
        description="List of treatment indications"
    )
    clinical_trials: List[ClinicalTrialExtraction] = Field(
        default_factory=list,
        description="List of clinical trials"
    )
    milestones: List[MilestoneExtraction] = Field(
        default_factory=list,
        description="List of regulatory milestones"
    )
    partnerships: List[PartnershipExtraction] = Field(
        default_factory=list,
        description="List of partnerships"
    )
    
    # Relationship lists
    molecule_treats_indication: List[MoleculeTreatsIndication] = Field(
        default_factory=list,
        description="Relationships between molecules and indications"
    )
    molecule_in_trial: List[MoleculeInTrial] = Field(
        default_factory=list,
        description="Relationships between molecules and clinical trials"
    )
    molecule_has_mechanism: List[MoleculeHasMechanism] = Field(
        default_factory=list,
        description="Relationships between molecules and mechanisms"
    )
    combination_includes_molecule: List[CombinationIncludesMolecule] = Field(
        default_factory=list,
        description="Relationships between combinations and molecules"
    )
    partnership_for_molecule: List[PartnershipForMolecule] = Field(
        default_factory=list,
        description="Relationships between partnerships and molecules"
    )
    
    @property
    def entities(self) -> Dict[str, List]:
        """Backward compatibility: return entities as dict."""
        return {
            "molecules": self.molecules,
            "combinations": self.combinations,
            "targets": self.targets,
            "mechanisms": self.mechanisms,
            "diseases": self.diseases,
            "biomarkers": self.biomarkers,
            "indications": self.indications,
            "clinical_trials": self.clinical_trials,
            "milestones": self.milestones,
            "partnerships": self.partnerships
        }
    
    @property
    def relationships(self) -> Dict[str, List]:
        """Backward compatibility: return relationships as dict."""
        return {
            "molecule_treats_indication": self.molecule_treats_indication,
            "molecule_in_trial": self.molecule_in_trial,
            "molecule_has_mechanism": self.molecule_has_mechanism,
            "combination_includes_molecule": self.combination_includes_molecule,
            "partnership_for_molecule": self.partnership_for_molecule
        }

