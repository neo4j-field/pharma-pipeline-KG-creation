#!/usr/bin/env python3
"""
Data Quality Dashboard - Comprehensive graph quality metrics and validation.

This script analyzes the pharmaceutical pipeline knowledge graph and provides:
1. Completeness metrics (missing data)
2. Consistency checks (orphaned entities, broken relationships)
3. Duplication detection (potential quality issues)
4. Provenance coverage (traceability to source documents)
5. Entity distribution (portfolio balance)
6. Overall quality score (0-100)

Usage:
    # Run full quality report
    python scripts/quality_dashboard.py
    
    # Save report to markdown file
    python scripts/quality_dashboard.py --output quality_report.md
    
    # JSON output for programmatic use
    python scripts/quality_dashboard.py --format json
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple
from datetime import datetime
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


class QualityDashboard:
    """Comprehensive data quality analysis for pharmaceutical pipeline graph."""
    
    def __init__(self):
        """Initialize quality dashboard."""
        self.driver = GraphDatabase.driver(
            config.neo4j.uri,
            auth=(config.neo4j.user, config.neo4j.password)
        )
        self.metrics = {}
        self.issues = defaultdict(list)
    
    def close(self):
        """Close database connection."""
        self.driver.close()
    
    # ========================================
    # 1. COMPLETENESS METRICS
    # ========================================
    
    def check_completeness(self) -> Dict[str, Any]:
        """Check for missing critical data fields.
        
        Returns:
            Dict with completeness metrics
        """
        logger.info("=" * 70)
        logger.info("1. COMPLETENESS METRICS")
        logger.info("=" * 70)
        
        with self.driver.session(database=config.neo4j.database) as session:
            completeness = {}
            
            # Molecule completeness
            mol_query = """
            MATCH (m:Molecule)
            RETURN 
                count(m) as total,
                sum(CASE WHEN m.genericName IS NOT NULL THEN 1 ELSE 0 END) as with_generic,
                sum(CASE WHEN m.brandName IS NOT NULL THEN 1 ELSE 0 END) as with_brand,
                sum(CASE WHEN m.internalCode IS NOT NULL THEN 1 ELSE 0 END) as with_code
            """
            result = session.run(mol_query).single()
            
            if result and result['total'] > 0:
                completeness['molecules'] = {
                    'total': result['total'],
                    'with_generic': result['with_generic'],
                    'with_brand': result['with_brand'],
                    'with_code': result['with_code'],
                    'generic_pct': round(100.0 * result['with_generic'] / result['total'], 1),
                    'brand_pct': round(100.0 * result['with_brand'] / result['total'], 1),
                    'code_pct': round(100.0 * result['with_code'] / result['total'], 1)
                }
                
                logger.info(
                    "Molecules",
                    total=result['total'],
                    generic=f"{completeness['molecules']['generic_pct']}%",
                    brand=f"{completeness['molecules']['brand_pct']}%"
                )
            
            # ClinicalTrial completeness
            trial_query = """
            MATCH (ct:ClinicalTrial)
            RETURN 
                count(ct) as total,
                sum(CASE WHEN ct.nctId IS NOT NULL THEN 1 ELSE 0 END) as with_nct,
                sum(CASE WHEN ct.phase IS NOT NULL THEN 1 ELSE 0 END) as with_phase,
                sum(CASE WHEN ct.status IS NOT NULL THEN 1 ELSE 0 END) as with_status,
                sum(CASE WHEN ct.estimatedCompletion IS NOT NULL OR ct.actualCompletion IS NOT NULL THEN 1 ELSE 0 END) as with_dates
            """
            result = session.run(trial_query).single()
            
            if result and result['total'] > 0:
                completeness['trials'] = {
                    'total': result['total'],
                    'with_nct': result['with_nct'],
                    'with_phase': result['with_phase'],
                    'with_status': result['with_status'],
                    'with_dates': result['with_dates'],
                    'nct_pct': round(100.0 * result['with_nct'] / result['total'], 1),
                    'phase_pct': round(100.0 * result['with_phase'] / result['total'], 1),
                    'status_pct': round(100.0 * result['with_status'] / result['total'], 1),
                    'dates_pct': round(100.0 * result['with_dates'] / result['total'], 1)
                }
                
                logger.info(
                    "Clinical Trials",
                    total=result['total'],
                    nct=f"{completeness['trials']['nct_pct']}%",
                    phase=f"{completeness['trials']['phase_pct']}%",
                    dates=f"{completeness['trials']['dates_pct']}%"
                )
            
            # Calculate overall completeness score
            total_checks = 0
            passed_checks = 0
            
            if 'molecules' in completeness:
                total_checks += 2  # generic + brand
                if completeness['molecules']['generic_pct'] >= 50:
                    passed_checks += 1
                if completeness['molecules']['brand_pct'] >= 30:
                    passed_checks += 1
            
            if 'trials' in completeness:
                total_checks += 3  # nct + phase + dates
                if completeness['trials']['nct_pct'] >= 80:
                    passed_checks += 1
                if completeness['trials']['phase_pct'] >= 90:
                    passed_checks += 1
                if completeness['trials']['dates_pct'] >= 60:
                    passed_checks += 1
            
            completeness['score'] = round(100.0 * passed_checks / total_checks, 1) if total_checks > 0 else 100.0
            
            logger.info(f"Completeness Score: {completeness['score']}%")
            
            return completeness
    
    # ========================================
    # 2. CONSISTENCY CHECKS
    # ========================================
    
    def check_consistency(self) -> Dict[str, Any]:
        """Check for orphaned entities and broken relationships.
        
        Returns:
            Dict with consistency metrics
        """
        logger.info("")
        logger.info("=" * 70)
        logger.info("2. CONSISTENCY CHECKS")
        logger.info("=" * 70)
        
        with self.driver.session(database=config.neo4j.database) as session:
            consistency = {}
            
            # Orphaned molecules (no DEVELOPS relationship)
            orphan_mol_query = """
            MATCH (m:Molecule)
            WHERE NOT EXISTS((m)<-[:DEVELOPS]-(:Company))
            RETURN count(m) as orphaned
            """
            result = session.run(orphan_mol_query).single()
            consistency['orphaned_molecules'] = result['orphaned'] if result else 0
            
            # Orphaned combinations (no DEVELOPS relationship)
            orphan_combo_query = """
            MATCH (c:Combination)
            WHERE NOT EXISTS((c)<-[:DEVELOPS]-(:Company))
            RETURN count(c) as orphaned
            """
            result = session.run(orphan_combo_query).single()
            consistency['orphaned_combinations'] = result['orphaned'] if result else 0
            
            # Entities without provenance
            no_prov_query = """
            MATCH (entity)
            WHERE (entity:Molecule OR entity:Disease OR entity:ClinicalTrial OR entity:Milestone)
              AND NOT EXISTS((entity)-[:EXTRACTED_FROM]->(:Page))
            RETURN labels(entity)[0] as entity_type, count(entity) as count
            """
            no_prov_result = session.run(no_prov_query)
            consistency['no_provenance'] = {record['entity_type']: record['count'] 
                                           for record in no_prov_result}
            
            # Trials without molecules
            trials_no_mol_query = """
            MATCH (ct:ClinicalTrial)
            WHERE NOT EXISTS((ct)<-[:IN_TRIAL]-(:Molecule))
              AND NOT EXISTS((ct)<-[:IN_TRIAL]-(:Combination))
            RETURN count(ct) as orphaned
            """
            result = session.run(trials_no_mol_query).single()
            consistency['trials_without_molecules'] = result['orphaned'] if result else 0
            
            # Mechanisms without categories
            mech_no_cat_query = """
            MATCH (m:Mechanism)
            WHERE NOT EXISTS((m)-[:IN_CATEGORY]->(:MechanismCategory))
            RETURN count(m) as orphaned
            """
            result = session.run(mech_no_cat_query).single()
            consistency['mechanisms_without_category'] = result['orphaned'] if result else 0
            
            # Calculate consistency score
            total_issues = (
                consistency['orphaned_molecules'] +
                consistency['orphaned_combinations'] +
                consistency['trials_without_molecules'] +
                consistency['mechanisms_without_category'] +
                sum(consistency['no_provenance'].values())
            )
            
            consistency['total_issues'] = total_issues
            consistency['score'] = max(0, 100 - (total_issues * 2))  # -2 points per issue
            
            logger.info(f"Orphaned Molecules: {consistency['orphaned_molecules']}")
            logger.info(f"Orphaned Combinations: {consistency['orphaned_combinations']}")
            logger.info(f"Trials without Molecules: {consistency['trials_without_molecules']}")
            logger.info(f"Mechanisms without Category: {consistency['mechanisms_without_category']}")
            
            if consistency['no_provenance']:
                logger.warning("Entities without Provenance:")
                for entity_type, count in consistency['no_provenance'].items():
                    logger.warning(f"  {entity_type}: {count}")
            
            logger.info(f"Consistency Score: {consistency['score']}%")
            
            return consistency
    
    # ========================================
    # 3. DUPLICATION DETECTION
    # ========================================
    
    def check_duplicates(self) -> Dict[str, Any]:
        """Check for potential duplicate entities.
        
        Returns:
            Dict with duplication metrics
        """
        logger.info("")
        logger.info("=" * 70)
        logger.info("3. DUPLICATION DETECTION")
        logger.info("=" * 70)
        
        with self.driver.session(database=config.neo4j.database) as session:
            duplicates = {}
            
            # Case-insensitive duplicates per entity type
            entity_types = ['Molecule', 'Disease', 'Target', 'Mechanism', 'TherapeuticArea', 'Modality']
            
            for entity_type in entity_types:
                dup_query = f"""
                MATCH (n:{entity_type})
                WITH toLower(n.name) as lower_name, collect(n.name) as variants, count(*) as count
                WHERE count > 1
                RETURN lower_name, variants, count
                ORDER BY count DESC
                LIMIT 10
                """
                
                result = session.run(dup_query)
                dup_list = [
                    {
                        'lower_name': record['lower_name'],
                        'variants': record['variants'],
                        'count': record['count']
                    }
                    for record in result
                ]
                
                duplicates[entity_type] = {
                    'total_duplicates': len(dup_list),
                    'examples': dup_list[:5]  # Top 5 examples
                }
                
                if dup_list:
                    logger.warning(f"{entity_type}: {len(dup_list)} duplicate groups found")
                    for dup in dup_list[:3]:  # Show top 3
                        logger.warning(f"  {dup['variants']} ({dup['count']} variants)")
                else:
                    logger.info(f"{entity_type}: ✅ No duplicates")
            
            # Calculate duplication score
            total_dup_groups = sum(d['total_duplicates'] for d in duplicates.values())
            duplicates['total_duplicate_groups'] = total_dup_groups
            duplicates['score'] = max(0, 100 - (total_dup_groups * 2))  # -2 points per duplicate group
            
            logger.info(f"Duplication Score: {duplicates['score']}%")
            
            return duplicates
    
    # ========================================
    # 4. PROVENANCE COVERAGE
    # ========================================
    
    def check_provenance(self) -> Dict[str, Any]:
        """Check provenance traceability to source documents.
        
        Returns:
            Dict with provenance metrics
        """
        logger.info("")
        logger.info("=" * 70)
        logger.info("4. PROVENANCE COVERAGE")
        logger.info("=" * 70)
        
        with self.driver.session(database=config.neo4j.database) as session:
            provenance = {}
            
            # Provenance coverage per entity type
            prov_query = """
            MATCH (entity)
            WHERE entity:Molecule OR entity:Disease OR entity:ClinicalTrial OR 
                  entity:Milestone OR entity:Partnership OR entity:Biomarker
            WITH labels(entity)[0] as entity_type, entity
            OPTIONAL MATCH (entity)-[:EXTRACTED_FROM]->(:Page)<-[:HAS_PAGE]-(:Document)<-[:PUBLISHED]-(c:Company)
            RETURN 
                entity_type,
                count(entity) as total,
                count(c) as with_provenance,
                100.0 * count(c) / count(entity) as provenance_pct
            ORDER BY entity_type
            """
            
            result = session.run(prov_query)
            prov_data = [
                {
                    'entity_type': record['entity_type'],
                    'total': record['total'],
                    'with_provenance': record['with_provenance'],
                    'provenance_pct': round(record['provenance_pct'], 1)
                }
                for record in result
            ]
            
            provenance['by_entity'] = prov_data
            
            for record in prov_data:
                status = "✅" if record['provenance_pct'] == 100.0 else "⚠️"
                logger.info(
                    f"{status} {record['entity_type']}: {record['provenance_pct']}% "
                    f"({record['with_provenance']}/{record['total']})"
                )
            
            # Overall provenance score
            if prov_data:
                avg_prov = sum(r['provenance_pct'] for r in prov_data) / len(prov_data)
                provenance['score'] = round(avg_prov, 1)
            else:
                provenance['score'] = 100.0
            
            logger.info(f"Provenance Score: {provenance['score']}%")
            
            return provenance
    
    # ========================================
    # 5. ENTITY DISTRIBUTION
    # ========================================
    
    def check_distribution(self) -> Dict[str, Any]:
        """Check entity distribution across companies and categories.
        
        Returns:
            Dict with distribution metrics
        """
        logger.info("")
        logger.info("=" * 70)
        logger.info("5. ENTITY DISTRIBUTION")
        logger.info("=" * 70)
        
        with self.driver.session(database=config.neo4j.database) as session:
            distribution = {}
            
            # Molecules per company
            mol_by_company_query = """
            MATCH (c:Company)-[:DEVELOPS]->(m:Molecule)
            RETURN c.name as company, count(m) as molecule_count
            ORDER BY molecule_count DESC
            """
            result = session.run(mol_by_company_query)
            distribution['molecules_by_company'] = [
                {'company': record['company'], 'count': record['molecule_count']}
                for record in result
            ]
            
            # Modalities distribution
            modality_query = """
            MATCH (mod:Modality)<-[:HAS_MODALITY]-(m:Molecule)
            RETURN mod.name as modality, count(m) as molecule_count
            ORDER BY molecule_count DESC
            LIMIT 10
            """
            result = session.run(modality_query)
            distribution['top_modalities'] = [
                {'modality': record['modality'], 'count': record['molecule_count']}
                for record in result
            ]
            
            # Therapeutic areas distribution
            ta_query = """
            MATCH (ta:TherapeuticArea)<-[:IN_THERAPEUTIC_AREA]-(d:Disease)
            RETURN ta.name as therapeutic_area, count(DISTINCT d) as disease_count
            ORDER BY disease_count DESC
            LIMIT 10
            """
            result = session.run(ta_query)
            distribution['top_therapeutic_areas'] = [
                {'area': record['therapeutic_area'], 'count': record['disease_count']}
                for record in result
            ]
            
            logger.info("Molecules by Company:")
            for item in distribution['molecules_by_company']:
                logger.info(f"  {item['company']}: {item['count']}")
            
            logger.info("\nTop Modalities:")
            for item in distribution['top_modalities'][:5]:
                logger.info(f"  {item['modality']}: {item['count']}")
            
            logger.info("\nTop Therapeutic Areas:")
            for item in distribution['top_therapeutic_areas'][:5]:
                logger.info(f"  {item['area']}: {item['count']}")
            
            return distribution
    
    # ========================================
    # 6. RELATIONSHIP STATISTICS
    # ========================================
    
    def check_relationships(self) -> Dict[str, Any]:
        """Check key relationship counts and patterns.
        
        Returns:
            Dict with relationship statistics
        """
        logger.info("")
        logger.info("=" * 70)
        logger.info("6. RELATIONSHIP STATISTICS")
        logger.info("=" * 70)
        
        with self.driver.session(database=config.neo4j.database) as session:
            relationships = {}
            
            # Count key relationship types
            rel_query = """
            MATCH ()-[r]->()
            WHERE type(r) IN ['DEVELOPS', 'SAME_AS', 'INVOLVES', 'TREATS', 'IN_TRIAL', 
                              'HAS_MODALITY', 'IN_CATEGORY', 'IN_THERAPEUTIC_AREA', 
                              'IN_REGION', 'EXTRACTED_FROM']
            RETURN type(r) as rel_type, count(r) as count
            ORDER BY count DESC
            """
            
            result = session.run(rel_query)
            relationships['by_type'] = [
                {'type': record['rel_type'], 'count': record['count']}
                for record in result
            ]
            
            logger.info("Key Relationships:")
            for item in relationships['by_type']:
                logger.info(f"  {item['type']}: {item['count']}")
            
            return relationships
    
    # ========================================
    # 7. OVERALL QUALITY SCORE
    # ========================================
    
    def calculate_overall_score(self) -> Dict[str, Any]:
        """Calculate overall quality score from all metrics.
        
        Returns:
            Dict with overall score and grade
        """
        logger.info("")
        logger.info("=" * 70)
        logger.info("OVERALL QUALITY SCORE")
        logger.info("=" * 70)
        
        # Weighted average
        weights = {
            'completeness': 0.25,
            'consistency': 0.30,
            'duplicates': 0.20,
            'provenance': 0.25
        }
        
        scores = {
            'completeness': self.metrics.get('completeness', {}).get('score', 100),
            'consistency': self.metrics.get('consistency', {}).get('score', 100),
            'duplicates': self.metrics.get('duplicates', {}).get('score', 100),
            'provenance': self.metrics.get('provenance', {}).get('score', 100)
        }
        
        overall_score = sum(scores[k] * weights[k] for k in weights.keys())
        
        # Determine grade
        if overall_score >= 95:
            grade = "A+"
        elif overall_score >= 90:
            grade = "A"
        elif overall_score >= 85:
            grade = "A-"
        elif overall_score >= 80:
            grade = "B+"
        elif overall_score >= 75:
            grade = "B"
        elif overall_score >= 70:
            grade = "B-"
        else:
            grade = "C"
        
        result = {
            'overall_score': round(overall_score, 1),
            'grade': grade,
            'component_scores': scores,
            'weights': weights
        }
        
        logger.info(f"\n🎯 OVERALL QUALITY SCORE: {result['overall_score']}/100 (Grade: {result['grade']})")
        logger.info("\nBreakdown:")
        for component, score in scores.items():
            status = "✅" if score >= 90 else "⚠️" if score >= 70 else "❌"
            logger.info(f"  {status} {component.title()}: {score}% (weight: {weights[component]*100}%)")
        
        return result
    
    # ========================================
    # MAIN EXECUTION
    # ========================================
    
    def run_full_analysis(self) -> Dict[str, Any]:
        """Run complete quality analysis.
        
        Returns:
            Dict with all metrics
        """
        logger.info("=" * 70)
        logger.info("DATA QUALITY DASHBOARD")
        logger.info(f"Timestamp: {datetime.now().isoformat()}")
        logger.info("=" * 70)
        logger.info("")
        
        self.metrics['completeness'] = self.check_completeness()
        self.metrics['consistency'] = self.check_consistency()
        self.metrics['duplicates'] = self.check_duplicates()
        self.metrics['provenance'] = self.check_provenance()
        self.metrics['distribution'] = self.check_distribution()
        self.metrics['relationships'] = self.check_relationships()
        self.metrics['overall'] = self.calculate_overall_score()
        
        return self.metrics
    
    def generate_markdown_report(self, metrics: Dict[str, Any], output_file: str = None) -> str:
        """Generate markdown report from metrics.
        
        Args:
            metrics: Quality metrics
            output_file: Optional file path to save report
        
        Returns:
            Markdown report as string
        """
        report = f"""# Data Quality Dashboard Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Database:** {config.neo4j.database}

---

## 🎯 Overall Quality Score: {metrics['overall']['overall_score']}/100 (Grade: {metrics['overall']['grade']})

### Component Scores

| Component | Score | Weight | Status |
|-----------|-------|--------|--------|
| Completeness | {metrics['overall']['component_scores']['completeness']}% | 25% | {"✅" if metrics['overall']['component_scores']['completeness'] >= 90 else "⚠️"} |
| Consistency | {metrics['overall']['component_scores']['consistency']}% | 30% | {"✅" if metrics['overall']['component_scores']['consistency'] >= 90 else "⚠️"} |
| Duplicates | {metrics['overall']['component_scores']['duplicates']}% | 20% | {"✅" if metrics['overall']['component_scores']['duplicates'] >= 90 else "⚠️"} |
| Provenance | {metrics['overall']['component_scores']['provenance']}% | 25% | {"✅" if metrics['overall']['component_scores']['provenance'] >= 90 else "⚠️"} |

---

## 1. Completeness Metrics

### Molecules
- Total: {metrics['completeness']['molecules']['total']}
- With Generic Name: {metrics['completeness']['molecules']['generic_pct']}%
- With Brand Name: {metrics['completeness']['molecules']['brand_pct']}%

### Clinical Trials
- Total: {metrics['completeness']['trials']['total']}
- With NCT ID: {metrics['completeness']['trials']['nct_pct']}%
- With Phase: {metrics['completeness']['trials']['phase_pct']}%
- With Dates: {metrics['completeness']['trials']['dates_pct']}%

---

## 2. Consistency Checks

- Orphaned Molecules: {metrics['consistency']['orphaned_molecules']}
- Orphaned Combinations: {metrics['consistency']['orphaned_combinations']}
- Trials without Molecules: {metrics['consistency']['trials_without_molecules']}
- Mechanisms without Category: {metrics['consistency']['mechanisms_without_category']}
- Total Issues: {metrics['consistency']['total_issues']}

---

## 3. Duplication Detection

Total Duplicate Groups: {metrics['duplicates']['total_duplicate_groups']}

"""
        
        # Add duplicate examples if found
        for entity_type, dup_data in metrics['duplicates'].items():
            if entity_type not in ['total_duplicate_groups', 'score'] and dup_data['total_duplicates'] > 0:
                report += f"\n### {entity_type} Duplicates ({dup_data['total_duplicates']} groups)\n\n"
                for dup in dup_data['examples']:
                    report += f"- `{dup['lower_name']}`: {dup['variants']}\n"
        
        report += """
---

## 4. Provenance Coverage

| Entity Type | Total | With Provenance | Coverage |
|-------------|-------|-----------------|----------|
"""
        
        for item in metrics['provenance']['by_entity']:
            report += f"| {item['entity_type']} | {item['total']} | {item['with_provenance']} | {item['provenance_pct']}% |\n"
        
        report += f"""
---

## 5. Entity Distribution

### Molecules by Company

| Company | Count |
|---------|-------|
"""
        
        for item in metrics['distribution']['molecules_by_company']:
            report += f"| {item['company']} | {item['count']} |\n"
        
        report += """
### Top Modalities

| Modality | Molecules |
|----------|-----------|
"""
        
        for item in metrics['distribution']['top_modalities']:
            report += f"| {item['modality']} | {item['count']} |\n"
        
        report += """
### Top Therapeutic Areas

| Area | Diseases |
|------|----------|
"""
        
        for item in metrics['distribution']['top_therapeutic_areas']:
            report += f"| {item['area']} | {item['count']} |\n"
        
        report += """
---

## 6. Relationship Statistics

| Relationship Type | Count |
|-------------------|-------|
"""
        
        for item in metrics['relationships']['by_type']:
            report += f"| {item['type']} | {item['count']} |\n"
        
        report += f"""
---

## 📋 Summary & Recommendations

**Overall Assessment:** {"Excellent data quality! 🎉" if metrics['overall']['overall_score'] >= 90 else "Good data quality with some areas for improvement. ✅" if metrics['overall']['overall_score'] >= 80 else "Data quality needs attention. ⚠️"}

**Key Strengths:**
"""
        
        # List high-scoring components
        for component, score in metrics['overall']['component_scores'].items():
            if score >= 90:
                report += f"- {component.title()}: {score}%\n"
        
        report += "\n**Areas for Improvement:**\n"
        
        # List low-scoring components
        for component, score in metrics['overall']['component_scores'].items():
            if score < 90:
                report += f"- {component.title()}: {score}%\n"
        
        report += f"""
---

**Generated by:** Data Quality Dashboard  
**Timestamp:** {datetime.now().isoformat()}
"""
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(report)
            logger.info(f"Report saved to: {output_file}")
        
        return report


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Data Quality Dashboard - Comprehensive graph quality analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--output",
        type=str,
        help="Save report to markdown file (e.g., quality_report.md)"
    )
    
    parser.add_argument(
        "--format",
        type=str,
        choices=['console', 'json', 'markdown'],
        default='console',
        help="Output format (default: console)"
    )
    
    args = parser.parse_args()
    
    # Initialize dashboard
    dashboard = QualityDashboard()
    
    try:
        # Run analysis
        metrics = dashboard.run_full_analysis()
        
        # Output results
        if args.format == 'json':
            print(json.dumps(metrics, indent=2))
        elif args.format == 'markdown' or args.output:
            report = dashboard.generate_markdown_report(metrics, args.output)
            if not args.output:
                print(report)
        # else: console output already logged
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("✅ Quality analysis complete!")
        logger.info("=" * 70)
    
    finally:
        dashboard.close()


if __name__ == "__main__":
    main()

