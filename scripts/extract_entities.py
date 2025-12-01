#!/usr/bin/env python3
"""
Entity extraction CLI script for pharmaceutical pipeline documents.

This script extracts entities and relationships from document pages using
LLM vision models, with support for page-level parallel processing.

KEY FEATURE: When using --all, pages from ALL documents are processed in parallel
(not sequentially document-by-document), maximizing throughput and resource utilization.

Usage:
    # Extract from single document (all pages in parallel)
    python scripts/extract_entities.py --document-id abbvie_pipeline_2024
    
    # Extract from all documents (PAGE-LEVEL PARALLELIZATION across all docs!)
    python scripts/extract_entities.py --all --parallel 30
    
    # Control parallelism (applies globally across all pages)
    python scripts/extract_entities.py --document-id abbvie_pipeline_2024 --parallel 10
    
    # Extract specific pages only
    python scripts/extract_entities.py --document-id abbvie_pipeline_2024 --pages 5 7 10
"""

import sys
import argparse
import asyncio
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from collections import defaultdict

import pandas as pd
import structlog
from neo4j import GraphDatabase

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.config import config
from pipeline.llm_extractor import LLMExtractor
from pipeline.neo4j_loader import Neo4jLoader


# Configure structured logging
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer()
    ]
)

logger = structlog.get_logger()


def load_document_metadata(metadata_csv: Path) -> pd.DataFrame:
    """Load document metadata from CSV file."""
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")
    
    df = pd.read_csv(metadata_csv)
    required_cols = ["documentId", "company", "name", "date", "documentType", "location"]
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"CSV missing required columns: {missing_cols}")
    
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["url"] = df["url"].fillna("")
    
    return df


def get_document_pages(document_id: str, page_numbers: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """Fetch pages from Neo4j for extraction (single document).
    
    Args:
        document_id: Document ID
        page_numbers: Optional list of specific page numbers. If None, fetch all pages.
    
    Returns:
        List of page data dicts
    """
    driver = GraphDatabase.driver(
        config.neo4j.uri,
        auth=(config.neo4j.user, config.neo4j.password)
    )
    
    try:
        with driver.session(database=config.neo4j.database) as session:
            if page_numbers:
                query = """
                MATCH (d:Document {id: $document_id})-[:HAS_PAGE]->(p:Page)
                WHERE p.pageNumber IN $page_numbers
                MATCH (d)<-[:PUBLISHED]-(c:Company)
                RETURN p.id as page_id,
                       p.pageNumber as page_number,
                       p.extractedImage as image_base64,
                       p.extractedText as extracted_text,
                       d.name as document_name,
                       c.name as company_name,
                       d.id as document_id
                ORDER BY p.pageNumber
                """
                result = session.run(query, document_id=document_id, page_numbers=page_numbers)
            else:
                query = """
                MATCH (d:Document {id: $document_id})-[:HAS_PAGE]->(p:Page)
                MATCH (d)<-[:PUBLISHED]-(c:Company)
                RETURN p.id as page_id,
                       p.pageNumber as page_number,
                       p.extractedImage as image_base64,
                       p.extractedText as extracted_text,
                       d.name as document_name,
                       c.name as company_name,
                       d.id as document_id
                ORDER BY p.pageNumber
                """
                result = session.run(query, document_id=document_id)
            
            pages = [dict(record) for record in result]
            
            if not pages:
                logger.error("No pages found for document", document_id=document_id)
                return []
            
            logger.info(
                "Fetched pages from Neo4j",
                document_id=document_id,
                total_pages=len(pages)
            )
            
            return pages
    finally:
        driver.close()


def get_all_pages(document_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Fetch ALL pages from multiple documents for extraction.
    
    Args:
        document_ids: Optional list of document IDs. If None, fetch from all documents.
    
    Returns:
        List of page data dicts (from all documents)
    """
    driver = GraphDatabase.driver(
        config.neo4j.uri,
        auth=(config.neo4j.user, config.neo4j.password)
    )
    
    try:
        with driver.session(database=config.neo4j.database) as session:
            if document_ids:
                query = """
                MATCH (d:Document)-[:HAS_PAGE]->(p:Page)
                WHERE d.id IN $document_ids
                MATCH (d)<-[:PUBLISHED]-(c:Company)
                RETURN p.id as page_id,
                       p.pageNumber as page_number,
                       p.extractedImage as image_base64,
                       p.extractedText as extracted_text,
                       d.name as document_name,
                       c.name as company_name,
                       d.id as document_id
                ORDER BY d.id, p.pageNumber
                """
                result = session.run(query, document_ids=document_ids)
            else:
                query = """
                MATCH (d:Document)-[:HAS_PAGE]->(p:Page)
                MATCH (d)<-[:PUBLISHED]-(c:Company)
                RETURN p.id as page_id,
                       p.pageNumber as page_number,
                       p.extractedImage as image_base64,
                       p.extractedText as extracted_text,
                       d.name as document_name,
                       c.name as company_name,
                       d.id as document_id
                ORDER BY d.id, p.pageNumber
                """
                result = session.run(query)
            
            pages = [dict(record) for record in result]
            
            if not pages:
                logger.error("No pages found")
                return []
            
            # Count pages per document
            doc_page_counts = defaultdict(int)
            for page in pages:
                doc_page_counts[page["document_id"]] += 1
            
            logger.info(
                "Fetched pages from Neo4j",
                total_pages=len(pages),
                total_documents=len(doc_page_counts),
                pages_per_doc=dict(doc_page_counts)
            )
            
            return pages
    finally:
        driver.close()


async def extract_from_page(
    page_data: Dict[str, Any],
    extractor: LLMExtractor,
    loader: Neo4jLoader,
    progress_counter: Dict[str, int]
) -> Dict[str, Any]:
    """Extract entities from a single page.
    
    Args:
        page_data: Page data from Neo4j
        extractor: LLM extractor instance
        loader: Neo4j loader instance
        progress_counter: Shared counter for progress tracking
    
    Returns:
        Dict with extraction results and stats
    """
    page_number = page_data["page_number"]
    document_id = page_data["document_id"]
    
    try:
        # Extract entities
        extraction = await extractor.extract_from_page(
            page_image_base64=page_data["image_base64"],
            document_id=document_id,
            page_number=page_number,
            context={
                "document_name": page_data["document_name"],
                "company_name": page_data["company_name"],
                "total_pages": 50  # Approximate, doesn't matter much
            },
            page_text=page_data.get("extracted_text")
        )
        
        # Load into Neo4j
        stats = loader.load_page_extraction(
            extraction=extraction,
            document_id=document_id,
            page_number=page_number
        )
        
        # Update progress
        progress_counter["completed"] += 1
        
        logger.info(
            f"✅ [{progress_counter['completed']}/{progress_counter['total']}] Page extracted",
            document_id=document_id,
            page_number=page_number,
            molecules=stats.get("molecules", 0),
            relationships=stats.get("molecule_treats_indication", 0) + stats.get("molecule_in_trial", 0)
        )
        
        return {
            "success": True,
            "document_id": document_id,
            "page_number": page_number,
            "stats": stats
        }
        
    except Exception as e:
        progress_counter["completed"] += 1
        logger.error(
            f"❌ [{progress_counter['completed']}/{progress_counter['total']}] Page failed",
            document_id=document_id,
            page_number=page_number,
            error=str(e),
            exc_info=True
        )
        
        return {
            "success": False,
            "document_id": document_id,
            "page_number": page_number,
            "error": str(e)
        }


async def extract_pages_parallel(
    pages: List[Dict[str, Any]],
    max_parallel: int = 15
) -> Dict[str, Any]:
    """Extract entities from pages in parallel (page-level parallelization).
    
    This function processes pages from potentially multiple documents in parallel,
    maximizing throughput by not waiting for one document to finish before starting another.
    
    Args:
        pages: List of page data dicts from Neo4j
        max_parallel: Maximum number of pages to process in parallel
    
    Returns:
        Dict with extraction summary (aggregated by document)
    """
    if not pages:
        return {"success": False, "error": "No pages provided"}
    
    logger.info("="*60)
    logger.info("PARALLEL ENTITY EXTRACTION (PAGE-LEVEL)")
    logger.info("="*60)
    
    # Count pages per document
    doc_page_counts = defaultdict(int)
    for page in pages:
        doc_page_counts[page["document_id"]] += 1
    
    logger.info(
        "Starting page-level parallel extraction",
        total_pages=len(pages),
        total_documents=len(doc_page_counts),
        max_parallel=max_parallel,
        documents=list(doc_page_counts.keys())
    )
    
    start_time = datetime.now()
    
    # Initialize extractor and loader
    extractor = LLMExtractor()
    
    driver = GraphDatabase.driver(
        config.neo4j.uri,
        auth=(config.neo4j.user, config.neo4j.password)
    )
    loader = Neo4jLoader(driver)
    
    # Progress counter (shared across all tasks)
    progress_counter = {"completed": 0, "total": len(pages)}
    
    try:
        # Process pages in parallel with semaphore to limit concurrency
        semaphore = asyncio.Semaphore(max_parallel)
        
        async def extract_with_limit(page_data):
            async with semaphore:
                return await extract_from_page(page_data, extractor, loader, progress_counter)
        
        # Run all extractions in parallel (across ALL documents)
        logger.info(f"Processing {len(pages)} pages with {max_parallel} workers...")
        results = await asyncio.gather(*[extract_with_limit(page) for page in pages])
        
        # Aggregate results by document
        doc_results = defaultdict(lambda: {
            "total_pages": 0,
            "successful": 0,
            "failed": 0,
            "failed_pages": [],
            "stats": defaultdict(int)
        })
        
        for result in results:
            doc_id = result["document_id"]
            doc_results[doc_id]["total_pages"] += 1
            
            if result["success"]:
                doc_results[doc_id]["successful"] += 1
                for key, value in result["stats"].items():
                    doc_results[doc_id]["stats"][key] += value
            else:
                doc_results[doc_id]["failed"] += 1
                doc_results[doc_id]["failed_pages"].append(result["page_number"])
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        # Overall summary
        total_successful = sum(r["success"] for r in results)
        total_failed = len(results) - total_successful
        
        logger.info("="*60)
        logger.info("EXTRACTION SUMMARY")
        logger.info("="*60)
        logger.info(
            "Overall extraction completed",
            total_pages=len(pages),
            total_documents=len(doc_results),
            successful=total_successful,
            failed=total_failed,
            duration_seconds=round(duration, 2),
            pages_per_minute=round(len(pages) / (duration / 60), 2) if duration > 0 else 0
        )
        
        # Per-document breakdown
        for doc_id, doc_data in doc_results.items():
            logger.info(
                f"Document: {doc_id}",
                pages=doc_data["total_pages"],
                successful=doc_data["successful"],
                failed=doc_data["failed"],
                **{k: v for k, v in doc_data["stats"].items() if v > 0}
            )
        
        if total_failed > 0:
            logger.warning(f"⚠️  {total_failed} pages failed across all documents")
        
        return {
            "success": True,
            "total_pages": len(pages),
            "total_documents": len(doc_results),
            "successful": total_successful,
            "failed": total_failed,
            "duration_seconds": round(duration, 2),
            "pages_per_minute": round(len(pages) / (duration / 60), 2) if duration > 0 else 0,
            "document_results": {doc_id: {
                "total_pages": data["total_pages"],
                "successful": data["successful"],
                "failed": data["failed"],
                "failed_pages": data["failed_pages"],
                "stats": dict(data["stats"])
            } for doc_id, data in doc_results.items()}
        }
        
    finally:
        await extractor.close()
        driver.close()


async def extract_document_parallel(
    document_id: str,
    page_numbers: Optional[List[int]] = None,
    max_parallel: int = 15
) -> Dict[str, Any]:
    """Extract entities from a single document (backward compatibility wrapper).
    
    Args:
        document_id: Document ID
        page_numbers: Optional list of specific pages to extract
        max_parallel: Maximum number of pages to process in parallel
    
    Returns:
        Dict with extraction summary
    """
    # Fetch pages for this document
    pages = get_document_pages(document_id, page_numbers)
    if not pages:
        return {"success": False, "error": "No pages found"}
    
    # Use the page-level extraction
    result = await extract_pages_parallel(pages, max_parallel)
    
    # Extract single document results
    if result["success"] and document_id in result["document_results"]:
        doc_result = result["document_results"][document_id]
        return {
            "success": True,
            "document_id": document_id,
            "total_pages": doc_result["total_pages"],
            "successful": doc_result["successful"],
            "failed": doc_result["failed"],
            "duration_seconds": result["duration_seconds"],
            "pages_per_minute": result["pages_per_minute"],
            "stats": doc_result["stats"],
            "failed_pages": doc_result["failed_pages"]
        }
    
    return result


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Extract entities from pharmaceutical pipeline documents"
    )
    
    parser.add_argument(
        "--document-id",
        type=str,
        help="Document ID to extract from"
    )
    
    parser.add_argument(
        "--all",
        action="store_true",
        help="Extract from all documents in metadata CSV"
    )
    
    parser.add_argument(
        "--pages",
        type=int,
        nargs="+",
        help="Specific page numbers to extract (default: all pages)"
    )
    
    parser.add_argument(
        "--parallel",
        type=int,
        default=15,
        help="Maximum number of pages to process in parallel (default: 15)"
    )
    
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path("documents_metadata.csv"),
        help="Path to document metadata CSV (default: documents_metadata.csv)"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.document_id and not args.all:
        parser.error("Must specify either --document-id or --all")
    
    if args.document_id and args.all:
        parser.error("Cannot specify both --document-id and --all")
    
    # Load metadata
    metadata_df = load_document_metadata(args.metadata_csv)
    
    # Process documents
    if args.all:
        logger.info("Extracting from all documents (PAGE-LEVEL PARALLELIZATION)", total=len(metadata_df))
        
        # Fetch ALL pages from ALL documents
        document_ids = metadata_df["documentId"].tolist()
        all_pages = get_all_pages(document_ids)
        
        if not all_pages:
            logger.error("No pages found across all documents")
            sys.exit(1)
        
        # Extract all pages in parallel (across all documents)
        result = asyncio.run(extract_pages_parallel(
            pages=all_pages,
            max_parallel=args.parallel
        ))
        
        if result["success"]:
            logger.info("🎉 All documents extracted successfully!")
            sys.exit(0)
        else:
            logger.error("❌ Extraction failed")
            sys.exit(1)
    else:
        # Single document
        result = asyncio.run(extract_document_parallel(
            document_id=args.document_id,
            page_numbers=args.pages,
            max_parallel=args.parallel
        ))
        
        if result["success"]:
            logger.info("🎉 Extraction completed successfully!")
            sys.exit(0)
        else:
            logger.error("❌ Extraction failed")
            sys.exit(1)


if __name__ == "__main__":
    main()

