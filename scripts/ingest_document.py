#!/usr/bin/env python3
"""
Document ingestion CLI script for pharmaceutical pipeline extraction.

Phase 1: Lexical graph creation (Document → Pages with text/images)
Phase 2: Entity extraction and relationship building (coming next)

Usage:
    # Ingest single document
    python scripts/ingest_document.py --document-id abbvie_pipeline_2024
    
    # Ingest all documents from CSV
    python scripts/ingest_document.py --all
    
    # Force re-ingest (skip existence check)
    python scripts/ingest_document.py --document-id abbvie_pipeline_2024 --force
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional

import pandas as pd
import structlog
from neo4j import GraphDatabase

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.config import config
from pipeline.pdf_processor import PDFProcessor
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
    """Load document metadata from CSV file.
    
    Args:
        metadata_csv: Path to CSV file
    
    Returns:
        DataFrame with document metadata
    
    Raises:
        FileNotFoundError: If CSV doesn't exist
        ValueError: If CSV has missing required columns
    """
    
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")
    
    df = pd.read_csv(metadata_csv)
    
    # Validate required columns
    required_cols = ["documentId", "company", "name", "date", "documentType", "location"]
    missing_cols = set(required_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"CSV missing required columns: {missing_cols}")
    
    # Parse dates
    df["date"] = pd.to_datetime(df["date"]).dt.date
    
    # Handle empty URLs
    df["url"] = df["url"].fillna("")
    
    logger.info(
        "Loaded document metadata",
        total_documents=len(df)
    )
    
    return df


def ingest_single_document(
    document_id: str,
    metadata_df: pd.DataFrame,
    pdf_processor: PDFProcessor,
    neo4j_loader: Neo4jLoader,
    force: bool = False
) -> bool:
    """Ingest a single document into Neo4j.
    
    Args:
        document_id: Document ID from CSV
        metadata_df: DataFrame with document metadata
        pdf_processor: PDF processor instance
        neo4j_loader: Neo4j loader instance
        force: If True, skip existence check and re-ingest
    
    Returns:
        True if successful, False otherwise
    """
    
    # Get document metadata
    doc_row = metadata_df[metadata_df["documentId"] == document_id]
    if doc_row.empty:
        logger.error(
            "Document ID not found in metadata CSV",
            document_id=document_id
        )
        return False
    
    doc_meta = doc_row.iloc[0].to_dict()
    
    # Check if document already exists
    if not force and neo4j_loader.document_exists(document_id):
        logger.warning(
            "Document already exists in database (use --force to re-ingest)",
            document_id=document_id
        )
        return False
    
    # Construct file path
    file_path = Path(doc_meta["location"])
    if not file_path.is_absolute():
        file_path = config.pipeline.data_dir.parent / file_path
    
    if not file_path.exists():
        logger.error(
            "PDF file not found",
            document_id=document_id,
            file_path=str(file_path)
        )
        return False
    
    logger.info(
        "Starting document ingestion",
        document_id=document_id,
        company=doc_meta["company"],
        file_path=str(file_path)
    )
    
    try:
        # Phase 1: Process PDF (extract pages and images)
        logger.info("Phase 1: Processing PDF...", document_id=document_id)
        doc_data = pdf_processor.process_pdf(
            file_path=file_path,
            document_id=document_id,
            metadata=doc_meta
        )
        
        # Phase 1: Load document structure into Neo4j
        logger.info("Phase 1: Loading document structure...", document_id=document_id)
        stats = neo4j_loader.load_document_structure(
            doc_data=doc_data,
            company_name=doc_meta["company"],
            doc_name=doc_meta["name"],
            doc_date=doc_meta["date"],
            doc_type=doc_meta["documentType"],
            url=doc_meta["url"] if doc_meta["url"] else None
        )
        
        # Verify structure
        logger.info("Verifying document structure...", document_id=document_id)
        verification = neo4j_loader.verify_document_structure(document_id)
        
        logger.info(
            "✅ Document ingestion completed successfully",
            **stats,
            verification=verification
        )
        
        return True
        
    except Exception as e:
        logger.error(
            "Document ingestion failed",
            document_id=document_id,
            error=str(e),
            exc_info=True
        )
        return False


def ingest_all_documents(
    metadata_df: pd.DataFrame,
    pdf_processor: PDFProcessor,
    neo4j_loader: Neo4jLoader,
    force: bool = False
) -> dict:
    """Ingest all documents from metadata CSV.
    
    Args:
        metadata_df: DataFrame with document metadata
        pdf_processor: PDF processor instance
        neo4j_loader: Neo4j loader instance
        force: If True, skip existence checks and re-ingest all
    
    Returns:
        Dictionary with ingestion statistics
    """
    
    total_docs = len(metadata_df)
    successful = 0
    failed = 0
    skipped = 0
    
    logger.info(
        "Starting batch document ingestion",
        total_documents=total_docs
    )
    
    for idx, row in metadata_df.iterrows():
        document_id = row["documentId"]
        
        logger.info(
            f"Processing document {idx + 1}/{total_docs}",
            document_id=document_id
        )
        
        success = ingest_single_document(
            document_id=document_id,
            metadata_df=metadata_df,
            pdf_processor=pdf_processor,
            neo4j_loader=neo4j_loader,
            force=force
        )
        
        if success:
            successful += 1
        elif not force and neo4j_loader.document_exists(document_id):
            skipped += 1
        else:
            failed += 1
    
    stats = {
        "total": total_docs,
        "successful": successful,
        "failed": failed,
        "skipped": skipped
    }
    
    logger.info(
        "Batch ingestion complete",
        **stats
    )
    
    return stats


def main():
    """Main CLI execution."""
    
    parser = argparse.ArgumentParser(
        description="Ingest pharmaceutical pipeline documents into Neo4j"
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--document-id",
        type=str,
        help="Ingest single document by ID"
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Ingest all documents from CSV"
    )
    
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingestion (skip existence check)"
    )
    
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=config.pipeline.metadata_csv,
        help="Path to document metadata CSV"
    )
    
    args = parser.parse_args()
    
    # Start ingestion
    start_time = datetime.now()
    logger.info("="*60)
    logger.info("Pharmaceutical Pipeline Document Ingestion - Phase 1")
    logger.info("="*60)
    logger.info(f"Start time: {start_time.isoformat()}")
    
    try:
        # Load metadata
        metadata_df = load_document_metadata(args.metadata_csv)
        
        # Initialize components
        logger.info("Initializing components...")
        pdf_processor = PDFProcessor(dpi=150)
        
        # Connect to Neo4j
        logger.info(f"Connecting to Neo4j: {config.neo4j.uri}")
        driver = GraphDatabase.driver(
            config.neo4j.uri,
            auth=(config.neo4j.user, config.neo4j.password)
        )
        driver.verify_connectivity()
        logger.info("✓ Connected to Neo4j")
        
        neo4j_loader = Neo4jLoader(driver)
        
        # Ingest document(s)
        if args.all:
            stats = ingest_all_documents(
                metadata_df=metadata_df,
                pdf_processor=pdf_processor,
                neo4j_loader=neo4j_loader,
                force=args.force
            )
            success = stats["successful"] > 0 and stats["failed"] == 0
        else:
            success = ingest_single_document(
                document_id=args.document_id,
                metadata_df=metadata_df,
                pdf_processor=pdf_processor,
                neo4j_loader=neo4j_loader,
                force=args.force
            )
        
        # Cleanup
        driver.close()
        
        # Summary
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        logger.info("="*60)
        logger.info(f"End time: {end_time.isoformat()}")
        logger.info(f"Duration: {duration:.2f} seconds")
        logger.info("="*60)
        
        if success:
            logger.info("🎉 Ingestion completed successfully!")
            sys.exit(0)
        else:
            logger.error("❌ Ingestion failed")
            sys.exit(1)
            
    except Exception as e:
        logger.error(
            "Fatal error during ingestion",
            error=str(e),
            exc_info=True
        )
        sys.exit(1)


if __name__ == "__main__":
    main()

