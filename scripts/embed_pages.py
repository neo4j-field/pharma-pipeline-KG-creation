#!/usr/bin/env python3
"""
Generate embeddings for page text and store in Neo4j.

This is an optional step that enables vector similarity search on pages.

Usage:
    # Embed pages from a single document
    python scripts/embed_pages.py --document-id abbvie_pipeline_2024
    
    # Embed all documents
    python scripts/embed_pages.py --all
    
    # Force re-embedding (even if embeddings exist)
    python scripts/embed_pages.py --all --force
    
    # Control parallelism
    python scripts/embed_pages.py --all --parallel 50
"""
import argparse
import asyncio
import sys
from pathlib import Path
from typing import List, Dict, Any
import structlog
from neo4j import GraphDatabase
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.config import config
from pipeline.embedder import PageEmbedder

logger = structlog.get_logger()


def fetch_pages_to_embed(
    driver: GraphDatabase.driver,
    document_id: str = None,
    force: bool = False
) -> List[Dict[str, Any]]:
    """
    Fetch pages from Neo4j that need embeddings.
    
    Args:
        driver: Neo4j driver
        document_id: Optional document ID to filter by
        force: If True, fetch all pages even if they have embeddings
    
    Returns:
        List of page data dicts
    """
    with driver.session(database=config.neo4j.database) as session:
        if document_id:
            if force:
                query = """
                MATCH (d:Document {id: $document_id})-[:HAS_PAGE]->(p:Page)
                WHERE p.extractedText IS NOT NULL
                RETURN p.id as page_id,
                       p.pageNumber as page_number,
                       p.extractedText as text,
                       d.id as document_id
                ORDER BY p.pageNumber
                """
            else:
                query = """
                MATCH (d:Document {id: $document_id})-[:HAS_PAGE]->(p:Page)
                WHERE p.extractedText IS NOT NULL 
                  AND p.embedding IS NULL
                RETURN p.id as page_id,
                       p.pageNumber as page_number,
                       p.extractedText as text,
                       d.id as document_id
                ORDER BY p.pageNumber
                """
            result = session.run(query, document_id=document_id)
        else:
            if force:
                query = """
                MATCH (d:Document)-[:HAS_PAGE]->(p:Page)
                WHERE p.extractedText IS NOT NULL
                RETURN p.id as page_id,
                       p.pageNumber as page_number,
                       p.extractedText as text,
                       d.id as document_id
                ORDER BY d.id, p.pageNumber
                """
            else:
                query = """
                MATCH (d:Document)-[:HAS_PAGE]->(p:Page)
                WHERE p.extractedText IS NOT NULL 
                  AND p.embedding IS NULL
                RETURN p.id as page_id,
                       p.pageNumber as page_number,
                       p.extractedText as text,
                       d.id as document_id
                ORDER BY d.id, p.pageNumber
                """
            result = session.run(query)
        
        pages = [dict(record) for record in result]
        
        logger.info(
            "Fetched pages to embed",
            total_pages=len(pages),
            document_id=document_id,
            force=force
        )
        
        return pages


def store_embeddings(
    driver: GraphDatabase.driver,
    embeddings: List[Dict[str, Any]]
) -> Dict[str, int]:
    """
    Store embeddings in Neo4j.
    
    Args:
        driver: Neo4j driver
        embeddings: List of dicts with 'page_id' and 'embedding'
    
    Returns:
        Dict with success/failure counts
    """
    successful_embeddings = [e for e in embeddings if e['success']]
    
    if not successful_embeddings:
        logger.warning("No successful embeddings to store")
        return {"stored": 0, "failed": len(embeddings)}
    
    with driver.session(database=config.neo4j.database) as session:
        query = """
        UNWIND $embeddings as item
        MATCH (p:Page {id: item.page_id})
        SET p.embedding = item.embedding,
            p.embeddingModel = $model,
            p.embeddingTimestamp = datetime()
        RETURN count(p) as count
        """
        
        embedding_data = [
            {
                "page_id": e['page_id'],
                "embedding": e['embedding']
            }
            for e in successful_embeddings
        ]
        
        result = session.run(
            query,
            embeddings=embedding_data,
            model=config.openai.embedding_model
        )
        
        stored_count = result.single()['count']
        failed_count = len(embeddings) - len(successful_embeddings)
        
        logger.info(
            "Embeddings stored",
            stored=stored_count,
            failed=failed_count
        )
        
        return {"stored": stored_count, "failed": failed_count}


def ensure_vector_index(driver: GraphDatabase.driver, embedder: PageEmbedder):
    """
    Ensure vector index exists in Neo4j.
    
    Args:
        driver: Neo4j driver
        embedder: PageEmbedder instance to get index config
    """
    index_config = embedder.get_vector_index_config()
    
    with driver.session(database=config.neo4j.database) as session:
        # Check if index exists
        check_query = """
        SHOW VECTOR INDEXES
        YIELD name
        WHERE name = $index_name
        RETURN count(*) as count
        """
        
        result = session.run(check_query, index_name=index_config['index_name'])
        exists = result.single()['count'] > 0
        
        if exists:
            logger.info(
                "Vector index already exists",
                index_name=index_config['index_name']
            )
            return
        
        # Create index
        create_query = f"""
        CREATE VECTOR INDEX {index_config['index_name']}
        FOR (p:{index_config['label']})
        ON p.{index_config['property']}
        OPTIONS {{
            indexConfig: {{
                `vector.dimensions`: {index_config['dimensions']},
                `vector.similarity_function`: '{index_config['similarity_function']}'
            }}
        }}
        """
        
        session.run(create_query)
        
        logger.info(
            "Vector index created",
            index_name=index_config['index_name'],
            dimensions=index_config['dimensions'],
            similarity_function=index_config['similarity_function']
        )


async def embed_pages_async(
    document_id: str = None,
    force: bool = False,
    max_parallel: int = 50
) -> Dict[str, Any]:
    """
    Embed pages asynchronously.
    
    Args:
        document_id: Optional document ID to filter by
        force: If True, re-embed pages even if they have embeddings
        max_parallel: Maximum number of parallel embedding requests
    
    Returns:
        Dict with statistics
    """
    start_time = datetime.now()
    
    # Initialize
    driver = GraphDatabase.driver(
        config.neo4j.uri,
        auth=(config.neo4j.user, config.neo4j.password)
    )
    
    embedder = PageEmbedder()
    
    # Ensure vector index exists
    ensure_vector_index(driver, embedder)
    
    # Fetch pages
    pages = fetch_pages_to_embed(driver, document_id=document_id, force=force)
    
    if not pages:
        logger.info("No pages to embed")
        driver.close()
        return {
            "total_pages": 0,
            "embedded": 0,
            "failed": 0,
            "duration_seconds": 0
        }
    
    logger.info(
        f"Embedding {len(pages)} pages with max {max_parallel} parallel..."
    )
    
    # Embed pages
    semaphore = asyncio.Semaphore(max_parallel)
    embeddings = await embedder.embed_batch(pages, semaphore=semaphore)
    
    # Store embeddings
    stats = store_embeddings(driver, embeddings)
    
    driver.close()
    
    duration = (datetime.now() - start_time).total_seconds()
    pages_per_minute = (len(pages) / duration) * 60 if duration > 0 else 0
    
    logger.info(
        "============================================================"
    )
    logger.info(
        "EMBEDDING SUMMARY"
    )
    logger.info(
        "============================================================"
    )
    logger.info(
        "Embedding completed",
        total_pages=len(pages),
        embedded=stats['stored'],
        failed=stats['failed'],
        duration_seconds=round(duration, 2),
        pages_per_minute=round(pages_per_minute, 2)
    )
    
    return {
        "total_pages": len(pages),
        "embedded": stats['stored'],
        "failed": stats['failed'],
        "duration_seconds": round(duration, 2),
        "pages_per_minute": round(pages_per_minute, 2)
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate embeddings for page text and store in Neo4j"
    )
    parser.add_argument(
        "--document-id",
        type=str,
        help="Document ID to process (e.g., 'abbvie_pipeline_2024')"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all documents"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed pages even if they already have embeddings"
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=50,
        help="Maximum number of parallel embedding requests (default: 50)"
    )
    
    args = parser.parse_args()
    
    if not args.document_id and not args.all:
        parser.error("Must specify either --document-id or --all")
    
    if args.all:
        logger.info("Embedding all documents")
        asyncio.run(
            embed_pages_async(
                document_id=None,
                force=args.force,
                max_parallel=args.parallel
            )
        )
    else:
        logger.info(f"Embedding document: {args.document_id}")
        asyncio.run(
            embed_pages_async(
                document_id=args.document_id,
                force=args.force,
                max_parallel=args.parallel
            )
        )


if __name__ == "__main__":
    main()

