#!/usr/bin/env python3
"""
Neo4j database setup script.

Creates constraints and indexes for the pharmaceutical pipeline knowledge graph schema.
Run this once before ingesting documents.

Usage:
    python scripts/setup_db.py
"""

import sys
from pathlib import Path

# Add parent directory to path to import pipeline modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from neo4j import GraphDatabase
from pipeline.config import config
import structlog

# Configure logging
logger = structlog.get_logger()


def create_constraints_and_indexes(driver):
    """Create all constraints and indexes for the schema.
    
    Constraints ensure uniqueness and create implicit indexes.
    Additional indexes improve query performance.
    """
    
    # Constraint and index definitions
    constraints = [
        # Document structure
        "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
        "CREATE CONSTRAINT page_id IF NOT EXISTS FOR (p:Page) REQUIRE p.id IS UNIQUE",
        
        # Core entities
        "CREATE CONSTRAINT company_name IF NOT EXISTS FOR (c:Company) REQUIRE c.name IS UNIQUE",
        "CREATE CONSTRAINT molecule_name IF NOT EXISTS FOR (m:Molecule) REQUIRE m.name IS UNIQUE",
        "CREATE CONSTRAINT combination_id IF NOT EXISTS FOR (c:Combination) REQUIRE c.id IS UNIQUE",
        "CREATE CONSTRAINT target_name IF NOT EXISTS FOR (t:Target) REQUIRE t.name IS UNIQUE",
        "CREATE CONSTRAINT modality_name IF NOT EXISTS FOR (m:Modality) REQUIRE m.name IS UNIQUE",
        
        # Disease context
        "CREATE CONSTRAINT disease_name IF NOT EXISTS FOR (d:Disease) REQUIRE d.name IS UNIQUE",
        "CREATE CONSTRAINT therapeutic_area_name IF NOT EXISTS FOR (t:TherapeuticArea) REQUIRE t.name IS UNIQUE",
        "CREATE CONSTRAINT indication_id IF NOT EXISTS FOR (i:Indication) REQUIRE i.id IS UNIQUE",
        "CREATE CONSTRAINT biomarker_name IF NOT EXISTS FOR (b:Biomarker) REQUIRE b.name IS UNIQUE",
        
        # Clinical development
        "CREATE CONSTRAINT clinical_trial_id IF NOT EXISTS FOR (c:ClinicalTrial) REQUIRE c.id IS UNIQUE",
        "CREATE CONSTRAINT milestone_id IF NOT EXISTS FOR (m:Milestone) REQUIRE m.id IS UNIQUE",
        "CREATE CONSTRAINT geography_region IF NOT EXISTS FOR (g:Geography) REQUIRE g.region IS UNIQUE",
        "CREATE CONSTRAINT partnership_id IF NOT EXISTS FOR (p:Partnership) REQUIRE p.id IS UNIQUE",
    ]
    
    # Additional indexes for query performance
    indexes = [
        # Document queries
        "CREATE INDEX document_company IF NOT EXISTS FOR (d:Document) ON (d.company)",
        "CREATE INDEX document_date IF NOT EXISTS FOR (d:Document) ON (d.date)",
        
        # Page navigation
        "CREATE INDEX page_number IF NOT EXISTS FOR (p:Page) ON (p.pageNumber)",
        
        # Molecule queries
        "CREATE INDEX molecule_brand_name IF NOT EXISTS FOR (m:Molecule) ON (m.brandName)",
        "CREATE INDEX molecule_internal_code IF NOT EXISTS FOR (m:Molecule) ON (m.internalCode)",
        
        # Clinical trial queries
        "CREATE INDEX trial_nct_id IF NOT EXISTS FOR (c:ClinicalTrial) ON (c.nctId)",
        "CREATE INDEX trial_phase IF NOT EXISTS FOR (c:ClinicalTrial) ON (c.phase)",
        "CREATE INDEX trial_status IF NOT EXISTS FOR (c:ClinicalTrial) ON (c.status)",
        
        # Milestone queries
        "CREATE INDEX milestone_date IF NOT EXISTS FOR (m:Milestone) ON (m.date)",
        "CREATE INDEX milestone_type IF NOT EXISTS FOR (m:Milestone) ON (m.type)",
    ]
    
    with driver.session() as session:
        # Create constraints
        logger.info("Creating constraints...")
        for constraint in constraints:
            try:
                session.run(constraint)
                # Extract constraint name from query
                constraint_name = constraint.split("IF NOT EXISTS")[0].split()[-1]
                logger.info(f"✓ Created constraint: {constraint_name}")
            except Exception as e:
                logger.warning(f"Constraint creation failed (may already exist): {e}")
        
        # Create indexes
        logger.info("Creating indexes...")
        for index in indexes:
            try:
                session.run(index)
                # Extract index name from query
                index_name = index.split("IF NOT EXISTS")[0].split()[-1]
                logger.info(f"✓ Created index: {index_name}")
            except Exception as e:
                logger.warning(f"Index creation failed (may already exist): {e}")
        
        logger.info("Database setup complete!")


def verify_setup(driver):
    """Verify that constraints and indexes were created successfully."""
    
    with driver.session() as session:
        # Count constraints
        result = session.run("SHOW CONSTRAINTS")
        constraints = list(result)
        logger.info(f"Total constraints: {len(constraints)}")
        
        # Count indexes
        result = session.run("SHOW INDEXES")
        indexes = list(result)
        logger.info(f"Total indexes: {len(indexes)}")


def main():
    """Main execution function."""
    
    logger.info("Starting Neo4j database setup...")
    logger.info(f"Connecting to: {config.neo4j.uri}")
    
    # Connect to Neo4j
    driver = GraphDatabase.driver(
        config.neo4j.uri,
        auth=(config.neo4j.user, config.neo4j.password)
    )
    
    try:
        # Test connection
        driver.verify_connectivity()
        logger.info("✓ Connected to Neo4j successfully")
        
        # Create constraints and indexes
        create_constraints_and_indexes(driver)
        
        # Verify setup
        verify_setup(driver)
        
        logger.info("🎉 Database setup completed successfully!")
        
    except Exception as e:
        logger.error(f"Database setup failed: {e}")
        sys.exit(1)
    finally:
        driver.close()


if __name__ == "__main__":
    main()

