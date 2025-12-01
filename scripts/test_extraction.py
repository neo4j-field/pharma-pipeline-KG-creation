#!/usr/bin/env python3
"""
Test entity extraction on a single page.

Quick test script to validate the extraction pipeline before running on full documents.

Usage:
    python scripts/test_extraction.py --document-id abbvie_pipeline_2024 --page 2
"""

import sys
import argparse
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from neo4j import GraphDatabase
import structlog

from pipeline.config import config
from pipeline.pdf_processor import PDFProcessor
from pipeline.llm_extractor import LLMExtractor
from pipeline.neo4j_loader import Neo4jLoader
import json

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer()
    ]
)

logger = structlog.get_logger()


async def test_page_extraction(document_id: str, page_number: int):
    """Test extraction on a single page."""
    
    logger.info("="*60)
    logger.info("Testing Page Extraction")
    logger.info("="*60)
    
    # Connect to Neo4j
    driver = GraphDatabase.driver(
        config.neo4j.uri,
        auth=(config.neo4j.user, config.neo4j.password)
    )
    
    try:
        # Get page data from Neo4j
        logger.info(f"Fetching page {page_number} from Neo4j...")
        with driver.session() as session:
            query = """
            MATCH (d:Document {id: $document_id})-[:HAS_PAGE]->(p:Page {pageNumber: $page_number})
            MATCH (d)<-[:PUBLISHED]-(c:Company)
            RETURN p.extractedImage as image_base64,
                   p.extractedText as extracted_text,
                   d.name as document_name,
                   c.name as company_name,
                   d.id as document_id
            """
            result = session.run(query, document_id=document_id, page_number=page_number)
            record = result.single()
            
            if not record:
                logger.error("Page not found in Neo4j. Have you ingested the document?")
                return
            
            page_data = dict(record)
        
        logger.info("Page data retrieved from Neo4j")
        
        # Initialize extractor
        extractor = LLMExtractor()
        
        # Extract entities
        logger.info(f"Extracting entities from page {page_number}...")
        logger.info(f"Using model: {extractor.model}")
        
        extraction = await extractor.extract_from_page(
            page_image_base64=page_data["image_base64"],
            document_id=page_data["document_id"],
            page_number=page_number,
            context={
                "document_name": page_data["document_name"],
                "company_name": page_data["company_name"],
                "total_pages": 10  # Approximate
            },
            page_text=page_data.get("extracted_text")  # Include extracted text for speed!
        )
        
        await extractor.close()
        
        # Display results
        logger.info("="*60)
        logger.info("EXTRACTION RESULTS")
        logger.info("="*60)
        
        # Count entities
        for entity_type, entities in extraction.entities.items():
            if entities:
                logger.info(f"{entity_type.upper()}: {len(entities)}")
                for entity in entities[:3]:  # Show first 3
                    logger.info(f"  - {entity}")
        
        # Count relationships
        for rel_type, rels in extraction.relationships.items():
            if rels:
                logger.info(f"{rel_type.upper()}: {len(rels)}")
                for rel in rels[:3]:  # Show first 3
                    logger.info(f"  - {rel}")
        
        # Save to file for review
        output_file = f"test_extraction_{document_id}_p{page_number}.json"
        with open(output_file, 'w') as f:
            json.dump(extraction.model_dump(), f, indent=2, default=str)
        logger.info(f"Full results saved to: {output_file}")
        
        # Ask if user wants to load into Neo4j
        logger.info("="*60)
        response = input("Load extraction into Neo4j? (y/n): ")
        
        if response.lower() == 'y':
            neo4j_loader = Neo4jLoader(driver)
            stats = neo4j_loader.load_page_extraction(
                extraction=extraction,
                document_id=document_id,
                page_number=page_number
            )
            logger.info("Extraction loaded into Neo4j!")
            logger.info(f"Stats: {stats}")
        
        logger.info("="*60)
        logger.info("Test completed successfully!")
        
    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
    finally:
        driver.close()


def main():
    parser = argparse.ArgumentParser(
        description="Test entity extraction on a single page"
    )
    parser.add_argument(
        "--document-id",
        type=str,
        required=True,
        help="Document ID (e.g., abbvie_pipeline_2024)"
    )
    parser.add_argument(
        "--page",
        type=int,
        required=True,
        help="Page number to test"
    )
    
    args = parser.parse_args()
    
    # Run async test
    asyncio.run(test_page_extraction(args.document_id, args.page))


if __name__ == "__main__":
    main()

