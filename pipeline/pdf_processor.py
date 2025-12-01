"""
PDF processing module for extracting pages and images.

Uses PyMuPDF (fitz) to extract text content and render page images
for vision model processing.
"""

import base64
from io import BytesIO
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass

import fitz  # PyMuPDF
import structlog

logger = structlog.get_logger()


@dataclass
class PageData:
    """Data container for a single PDF page.
    
    Attributes:
        page_number: 1-indexed page number
        extracted_text: OCR/text content from the page
        image_base64: Base64-encoded PNG image of the page for vision model
        width: Page width in points
        height: Page height in points
    """
    
    page_number: int
    extracted_text: str
    image_base64: str
    width: float
    height: float


@dataclass
class DocumentData:
    """Data container for a processed PDF document.
    
    Attributes:
        document_id: Unique document identifier
        file_path: Path to the PDF file
        total_pages: Total number of pages
        pages: List of processed page data
        metadata: Additional document metadata
    """
    
    document_id: str
    file_path: Path
    total_pages: int
    pages: List[PageData]
    metadata: Dict[str, any]


class PDFProcessor:
    """Process PDF documents to extract text and images.
    
    Handles PDF parsing, text extraction, and page image rendering
    for downstream LLM processing.
    
    Example:
        >>> processor = PDFProcessor()
        >>> doc_data = processor.process_pdf(
        ...     file_path=Path("data/pipeline.pdf"),
        ...     document_id="abbvie_2024"
        ... )
        >>> print(f"Extracted {doc_data.total_pages} pages")
    """
    
    def __init__(
        self,
        dpi: int = 150,
        image_format: str = "PNG"
    ):
        """Initialize PDF processor.
        
        Args:
            dpi: Resolution for page rendering (default: 150, good balance)
            image_format: Image format for page rendering (default: PNG)
        """
        self.dpi = dpi
        self.image_format = image_format
        logger.info(
            "PDFProcessor initialized",
            dpi=dpi,
            image_format=image_format
        )
    
    def process_pdf(
        self,
        file_path: Path,
        document_id: str,
        metadata: Dict[str, any] = None
    ) -> DocumentData:
        """Process a PDF file and extract all pages.
        
        Args:
            file_path: Path to the PDF file
            document_id: Unique identifier for the document
            metadata: Optional metadata dictionary
        
        Returns:
            DocumentData object with all extracted pages
        
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            fitz.FitzError: If PDF is corrupted or unreadable
        """
        
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        logger.info(
            "Processing PDF document",
            document_id=document_id,
            file_path=str(file_path)
        )
        
        # Open PDF document
        pdf_document = fitz.open(file_path)
        total_pages = len(pdf_document)
        
        logger.info(
            "PDF opened successfully",
            total_pages=total_pages
        )
        
        # Process each page
        pages = []
        for page_num in range(total_pages):
            page_data = self._process_page(
                pdf_document,
                page_num,
                document_id
            )
            pages.append(page_data)
            
            if (page_num + 1) % 10 == 0:
                logger.info(
                    f"Processed {page_num + 1}/{total_pages} pages",
                    document_id=document_id
                )
        
        pdf_document.close()
        
        logger.info(
            "PDF processing complete",
            document_id=document_id,
            pages_extracted=len(pages)
        )
        
        return DocumentData(
            document_id=document_id,
            file_path=file_path,
            total_pages=total_pages,
            pages=pages,
            metadata=metadata or {}
        )
    
    def _process_page(
        self,
        pdf_document: fitz.Document,
        page_num: int,
        document_id: str
    ) -> PageData:
        """Process a single page from the PDF.
        
        Args:
            pdf_document: Opened PyMuPDF document
            page_num: 0-indexed page number
            document_id: Document identifier for logging
        
        Returns:
            PageData object with extracted text and image
        """
        
        page = pdf_document[page_num]
        
        # Extract text content
        extracted_text = page.get_text("text")
        
        # Render page as image
        # Scale factor: dpi / 72 (72 is standard PDF resolution)
        zoom = self.dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        
        # Convert to PNG bytes
        img_bytes = pix.tobytes(self.image_format.lower())
        
        # Encode to base64
        image_base64 = base64.b64encode(img_bytes).decode('utf-8')
        
        # Get page dimensions
        rect = page.rect
        width = rect.width
        height = rect.height
        
        logger.debug(
            "Page processed",
            document_id=document_id,
            page_number=page_num + 1,
            text_length=len(extracted_text),
            image_size_kb=len(img_bytes) / 1024
        )
        
        return PageData(
            page_number=page_num + 1,  # 1-indexed for display
            extracted_text=extracted_text,
            image_base64=image_base64,
            width=width,
            height=height
        )
    
    def get_page_preview(
        self,
        page_data: PageData,
        max_text_length: int = 200
    ) -> str:
        """Get a text preview of a page for debugging.
        
        Args:
            page_data: PageData object
            max_text_length: Maximum characters to show
        
        Returns:
            Formatted preview string
        """
        
        text_preview = page_data.extracted_text[:max_text_length]
        if len(page_data.extracted_text) > max_text_length:
            text_preview += "..."
        
        return f"""
Page {page_data.page_number}
Dimensions: {page_data.width:.1f} x {page_data.height:.1f} pts
Text length: {len(page_data.extracted_text)} chars
Image size: {len(page_data.image_base64) / 1024:.1f} KB (base64)

Text preview:
{text_preview}
"""

