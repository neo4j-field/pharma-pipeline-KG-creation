"""
LLM-based entity extraction using vision models.

Handles extraction from page images using OpenAI's vision API with structured outputs.
Includes retry logic, error handling, and parallel processing support.
"""

import asyncio
import json
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime

import aiohttp
import structlog
from openai import AsyncOpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)

from pipeline.config import config
from pipeline.models import PageExtractionOutput
from pipeline.prompts import SYSTEM_PROMPT, get_extraction_prompt

logger = structlog.get_logger()


class ExtractionError(Exception):
    """Custom exception for extraction failures."""
    pass


class LLMExtractor:
    """Extract structured entities from page images using vision LLM.
    
    Features:
    - Vision model support (processes page images)
    - Structured output with Pydantic validation
    - Async/parallel processing
    - Automatic retries with exponential backoff
    - Failed extraction logging
    
    Example:
        >>> extractor = LLMExtractor()
        >>> result = await extractor.extract_from_page(
        ...     page_image_base64="...",
        ...     document_id="abbvie_2024",
        ...     page_number=1,
        ...     context={...}
        ... )
    """
    
    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_retries: int = 3,
        timeout: int = 300
    ):
        """Initialize LLM extractor.
        
        Args:
            model: OpenAI model name (defaults to config.EXTRACT_MODEL)
            temperature: Sampling temperature (0 = deterministic)
            max_retries: Maximum retry attempts for failed extractions
            timeout: Request timeout in seconds (default: 300 = 5 minutes for dense pages)
        """
        self.model = model or config.openai.extract_model
        self.temperature = temperature
        self.max_retries = max_retries
        self.timeout = timeout
        
        # Initialize OpenAI client
        self.client = AsyncOpenAI(
            api_key=config.openai.openai_api_key,
            timeout=timeout
        )
        
        logger.info(
            "LLMExtractor initialized",
            model=self.model,
            temperature=temperature,
            max_retries=max_retries
        )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=10),
        retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
        reraise=True
    )
    async def extract_from_page(
        self,
        page_image_base64: str,
        document_id: str,
        page_number: int,
        context: Dict[str, Any],
        page_text: Optional[str] = None
    ) -> PageExtractionOutput:
        """Extract structured data from a single page image (with optional text).
        
        Uses OpenAI's vision API with structured outputs to extract entities
        and relationships from the page. If page_text is provided, it's included
        to improve accuracy and speed.
        
        Args:
            page_image_base64: Base64-encoded page image
            document_id: Document identifier
            page_number: Page number
            context: Context dict with document_name, company_name, total_pages
            page_text: Optional extracted text from the page (for faster, more accurate extraction)
        
        Returns:
            PageExtractionOutput with extracted entities and relationships
        
        Raises:
            ExtractionError: If extraction fails after retries
        """
        
        logger.info(
            "Starting page extraction",
            document_id=document_id,
            page_number=page_number,
            model=self.model
        )
        
        # Generate prompt with context
        base_prompt = get_extraction_prompt(
            document_name=context.get("document_name", "Unknown"),
            company_name=context.get("company_name", "Unknown"),
            page_number=page_number,
            total_pages=context.get("total_pages", 1)
        )
        
        # If page text is provided, include it to improve speed and accuracy
        if page_text:
            user_prompt = f"""PAGE TEXT (extracted from PDF):
---
{page_text}
---

{base_prompt}

Use the page text above for entity names and data, and the image below to understand layout, structure, and visual context (tables, phases, etc.).
"""
        else:
            user_prompt = base_prompt
        
        try:
            # Prepare API call parameters
            api_params = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": user_prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{page_image_base64}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                "response_format": PageExtractionOutput,
                "reasoning_effort": "minimal"  # Use minimal reasoning for speed
            }
            
            # Only add temperature if model supports it (some models like gpt-5-nano don't)
            if self.temperature is not None and self.temperature != 1.0:
                # gpt-5-nano and similar models only support temperature=1 (default)
                # Don't send temperature parameter for these models
                if "gpt-5" not in self.model.lower():
                    api_params["temperature"] = self.temperature
            
            # Call OpenAI API with vision + structured output
            response = await self.client.beta.chat.completions.parse(**api_params)
            
            # Extract parsed response
            extraction = response.choices[0].message.parsed
            
            if extraction is None:
                raise ExtractionError("Failed to parse structured output")
            
            # Log extraction statistics
            entity_counts = {
                entity_type: len(entities)
                for entity_type, entities in extraction.entities.items()
                if entities
            }
            relationship_counts = {
                rel_type: len(rels)
                for rel_type, rels in extraction.relationships.items()
                if rels
            }
            
            logger.info(
                "Page extraction completed",
                document_id=document_id,
                page_number=page_number,
                entities=entity_counts,
                relationships=relationship_counts,
                tokens_used=response.usage.total_tokens if response.usage else 0
            )
            
            return extraction
            
        except Exception as e:
            logger.error(
                "Page extraction failed",
                document_id=document_id,
                page_number=page_number,
                error=str(e),
                exc_info=True
            )
            raise ExtractionError(f"Extraction failed: {str(e)}") from e
    
    async def extract_from_pages_parallel(
        self,
        pages_data: list,
        document_id: str,
        context: Dict[str, Any],
        max_concurrent: int = 5
    ) -> Dict[int, PageExtractionOutput]:
        """Extract from multiple pages in parallel with concurrency limit.
        
        Args:
            pages_data: List of dicts with page_number and image_base64
            document_id: Document identifier
            context: Context information
            max_concurrent: Maximum concurrent requests
        
        Returns:
            Dictionary mapping page_number to PageExtractionOutput
        """
        
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def extract_with_semaphore(page_info):
            async with semaphore:
                try:
                    result = await self.extract_from_page(
                        page_image_base64=page_info["image_base64"],
                        document_id=document_id,
                        page_number=page_info["page_number"],
                        context=context
                    )
                    return page_info["page_number"], result, None
                except Exception as e:
                    return page_info["page_number"], None, e
        
        # Execute all extractions in parallel
        logger.info(
            "Starting parallel extraction",
            document_id=document_id,
            total_pages=len(pages_data),
            max_concurrent=max_concurrent
        )
        
        tasks = [extract_with_semaphore(page) for page in pages_data]
        results = await asyncio.gather(*tasks)
        
        # Process results
        successful = {}
        failed = []
        
        for page_num, extraction, error in results:
            if error is None:
                successful[page_num] = extraction
            else:
                failed.append((page_num, error))
                await self._save_failed_extraction(
                    document_id=document_id,
                    page_number=page_num,
                    error=error
                )
        
        logger.info(
            "Parallel extraction completed",
            document_id=document_id,
            successful=len(successful),
            failed=len(failed)
        )
        
        if failed:
            logger.warning(
                "Some pages failed extraction",
                document_id=document_id,
                failed_pages=[page_num for page_num, _ in failed]
            )
        
        return successful
    
    async def _save_failed_extraction(
        self,
        document_id: str,
        page_number: int,
        error: Exception
    ) -> None:
        """Save failed extraction to disk for later review.
        
        Args:
            document_id: Document identifier
            page_number: Page number that failed
            error: Exception that occurred
        """
        
        failed_dir = config.pipeline.failed_extractions_dir
        failed_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{document_id}_p{page_number}_{timestamp}.json"
        filepath = failed_dir / filename
        
        failure_record = {
            "document_id": document_id,
            "page_number": page_number,
            "timestamp": timestamp,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "model": self.model,
            "max_retries": self.max_retries
        }
        
        with open(filepath, 'w') as f:
            json.dump(failure_record, f, indent=2)
        
        logger.debug(
            "Failed extraction saved",
            filepath=str(filepath)
        )
    
    async def close(self):
        """Close the OpenAI client connection."""
        await self.client.close()


# Convenience function for synchronous usage
def extract_page_sync(
    page_image_base64: str,
    document_id: str,
    page_number: int,
    context: Dict[str, Any],
    model: Optional[str] = None
) -> PageExtractionOutput:
    """Synchronous wrapper for extract_from_page.
    
    Args:
        page_image_base64: Base64-encoded page image
        document_id: Document identifier
        page_number: Page number
        context: Context information
        model: Optional model override
    
    Returns:
        PageExtractionOutput
    """
    extractor = LLMExtractor(model=model)
    
    async def run():
        try:
            result = await extractor.extract_from_page(
                page_image_base64=page_image_base64,
                document_id=document_id,
                page_number=page_number,
                context=context
            )
            return result
        finally:
            await extractor.close()
    
    return asyncio.run(run())

