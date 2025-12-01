"""
Embedding generation for page text using OpenAI embeddings API.
"""
import asyncio
from typing import List, Dict, Any, Optional
import structlog
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from pipeline.config import config

logger = structlog.get_logger()


class PageEmbedder:
    """Generate embeddings for page text using OpenAI embeddings API."""
    
    def __init__(
        self,
        model: Optional[str] = None,
        max_retries: int = 3,
        timeout: int = 60
    ):
        """
        Initialize the embedder.
        
        Args:
            model: OpenAI embedding model to use (default from config)
            max_retries: Number of retry attempts on failure
            timeout: API timeout in seconds
        """
        self.model = model or config.openai.embedding_model
        self.max_retries = max_retries
        self.timeout = timeout
        
        self.client = AsyncOpenAI(
            api_key=config.openai.openai_api_key,
            timeout=timeout
        )
        
        # Model specifications
        if "text-embedding-3-small" in self.model:
            self.dimensions = 1536
            self.max_tokens = 8191
        elif "text-embedding-3-large" in self.model:
            self.dimensions = 3072
            self.max_tokens = 8191
        elif "text-embedding-ada-002" in self.model:
            self.dimensions = 1536
            self.max_tokens = 8191
        else:
            # Default to text-embedding-3-small specs
            self.dimensions = 1536
            self.max_tokens = 8191
        
        logger.info(
            "PageEmbedder initialized",
            model=self.model,
            dimensions=self.dimensions,
            max_tokens=self.max_tokens,
            max_retries=max_retries,
            timeout=timeout
        )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    async def embed_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            metadata: Optional metadata for logging (e.g., page_id, page_number)
        
        Returns:
            List of floats representing the embedding vector
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding", metadata=metadata)
            return [0.0] * self.dimensions
        
        try:
            # Truncate if needed (should not be necessary for our pages)
            # OpenAI handles tokenization internally, but we can do rough estimate
            # ~4 chars per token as rough estimate
            estimated_tokens = len(text) // 4
            if estimated_tokens > self.max_tokens:
                logger.warning(
                    "Text exceeds token limit, truncating",
                    estimated_tokens=estimated_tokens,
                    max_tokens=self.max_tokens,
                    metadata=metadata
                )
                # Truncate to ~max_tokens * 4 chars
                text = text[:self.max_tokens * 4]
            
            response = await self.client.embeddings.create(
                model=self.model,
                input=text,
                encoding_format="float"
            )
            
            embedding = response.data[0].embedding
            
            logger.debug(
                "Embedding generated",
                dimensions=len(embedding),
                usage_tokens=response.usage.total_tokens,
                metadata=metadata
            )
            
            return embedding
        
        except Exception as e:
            logger.error(
                "Error generating embedding",
                error=str(e),
                metadata=metadata
            )
            raise
    
    async def embed_batch(
        self,
        texts: List[Dict[str, Any]],
        semaphore: Optional[asyncio.Semaphore] = None
    ) -> List[Dict[str, Any]]:
        """
        Generate embeddings for a batch of texts in parallel.
        
        Args:
            texts: List of dicts with 'page_id', 'text', and optional metadata
            semaphore: Optional semaphore for concurrency control
        
        Returns:
            List of dicts with 'page_id' and 'embedding'
        """
        if semaphore is None:
            semaphore = asyncio.Semaphore(50)  # Default high concurrency for embeddings
        
        async def embed_single(item: Dict[str, Any]) -> Dict[str, Any]:
            async with semaphore:
                page_id = item['page_id']
                text = item['text']
                metadata = {
                    'page_id': page_id,
                    'page_number': item.get('page_number'),
                    'document_id': item.get('document_id')
                }
                
                try:
                    embedding = await self.embed_text(text, metadata=metadata)
                    return {
                        'page_id': page_id,
                        'embedding': embedding,
                        'success': True,
                        'error': None
                    }
                except Exception as e:
                    logger.error(
                        "Failed to embed page",
                        page_id=page_id,
                        error=str(e)
                    )
                    return {
                        'page_id': page_id,
                        'embedding': None,
                        'success': False,
                        'error': str(e)
                    }
        
        tasks = [embed_single(item) for item in texts]
        results = await asyncio.gather(*tasks)
        
        success_count = sum(1 for r in results if r['success'])
        logger.info(
            "Batch embedding completed",
            total=len(results),
            successful=success_count,
            failed=len(results) - success_count
        )
        
        return results
    
    def get_vector_index_config(self) -> Dict[str, Any]:
        """
        Get the configuration for creating a Neo4j vector index.
        
        Returns:
            Dict with index configuration
        """
        return {
            "index_name": "page_text_embeddings",
            "label": "Page",
            "property": "embedding",
            "dimensions": self.dimensions,
            "similarity_function": "cosine"
        }

