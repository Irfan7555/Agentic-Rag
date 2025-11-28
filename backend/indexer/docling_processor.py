"""
Docling Document Processor
Handles document parsing and content extraction
"""
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
from loguru import logger

from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode

class DoclingProcessor:
    """
    Document processor using Docling for advanced document understanding
    """
    
    def __init__(self):
        """Initialize Docling processor"""
        # Configure Docling pipeline
        self.pipeline_options = PdfPipelineOptions(
            do_ocr=True,
            do_table_structure=True,
            table_former_mode=TableFormerMode.ACCURATE
        )
        
        # Initialize converter
        self.converter = DocumentConverter(
            allowed_formats=[
                InputFormat.PDF,
                InputFormat.DOCX,
                InputFormat.HTML,
                InputFormat.PPTX,
                InputFormat.IMAGE
                # MARKDOWN is handled through generic text processing
            ]
        )
        
        logger.info("Docling processor initialized")
    
    def process_document(self, file_path: str) -> Dict[str, Any]:
        """
        Process a document using Docling
        
        Args:
            file_path: Path to the document
        
        Returns:
            Processed document content with metadata
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        logger.info(f"Processing document with Docling: {file_path}")
        
        try:
            # Convert document
            result = self.converter.convert(
                source=str(file_path),
                pipeline_options=self.pipeline_options
            )
            
            # Extract content
            document_content = self._extract_content(result)
            
            # Extract metadata
            document_metadata = self._extract_metadata(result, file_path)
            
            # Extract structure
            document_structure = self._extract_structure(result)
            
            # Combine all information
            processed_doc = {
                "text": document_content["text"],
                "pages": document_content["pages"],
                "tables": document_content["tables"],
                "metadata": document_metadata,
                "structure": document_structure,
                "processing_timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"Successfully processed document: {file_path}")
            logger.debug(f"Extracted {len(processed_doc['text'])} characters, "
                        f"{len(processed_doc['pages'])} pages, "
                        f"{len(processed_doc['tables'])} tables")
            
            return processed_doc
            
        except Exception as e:
            logger.error(f"Error processing document with Docling: {str(e)}")
            # Fallback to basic text extraction
            return self._fallback_extraction(file_path)
    
    def _extract_content(self, docling_result) -> Dict[str, Any]:
        """
        Extract text content from Docling result
        
        Args:
            docling_result: Docling conversion result
        
        Returns:
            Extracted content
        """
        content = {
            "text": "",
            "pages": [],
            "tables": []
        }
        
        try:
            # Get the document
            document = docling_result.document
            
            # Extract full text
            content["text"] = document.export_to_markdown()
            
            # Extract page-wise content
            for page_num, page in enumerate(document.pages, 1):
                page_content = {
                    "page_number": page_num,
                    "text": page.text if hasattr(page, 'text') else "",
                    "elements": []
                }
                
                # Extract elements from page
                if hasattr(page, 'elements'):
                    for element in page.elements:
                        element_data = {
                            "type": element.type if hasattr(element, 'type') else "unknown",
                            "content": element.text if hasattr(element, 'text') else "",
                            "bbox": element.bbox if hasattr(element, 'bbox') else None
                        }
                        page_content["elements"].append(element_data)
                
                content["pages"].append(page_content)
            
            # Extract tables
            if hasattr(document, 'tables'):
                for table in document.tables:
                    table_data = {
                        "content": table.to_markdown() if hasattr(table, 'to_markdown') else str(table),
                        "page": table.page_number if hasattr(table, 'page_number') else None,
                        "caption": table.caption if hasattr(table, 'caption') else None
                    }
                    content["tables"].append(table_data)
            
        except Exception as e:
            logger.error(f"Error extracting content: {str(e)}")
            # Try to get basic text at least
            try:
                content["text"] = str(docling_result.document)
            except:
                content["text"] = ""
        
        return content
    
    def _extract_metadata(self, docling_result, file_path: Path) -> Dict[str, Any]:
        """
        Extract document metadata
        
        Args:
            docling_result: Docling conversion result
            file_path: Original file path
        
        Returns:
            Document metadata
        """
        metadata = {
            "filename": file_path.name,
            "file_path": str(file_path),
            "file_size": file_path.stat().st_size,
            "file_type": file_path.suffix[1:],
            "creation_date": datetime.fromtimestamp(file_path.stat().st_ctime).isoformat(),
            "modification_date": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()
        }
        
        try:
            document = docling_result.document
            
            # Extract document-specific metadata
            if hasattr(document, 'metadata'):
                doc_meta = document.metadata
                
                # Common metadata fields
                metadata.update({
                    "title": getattr(doc_meta, 'title', None),
                    "author": getattr(doc_meta, 'author', None),
                    "subject": getattr(doc_meta, 'subject', None),
                    "keywords": getattr(doc_meta, 'keywords', None),
                    "creator": getattr(doc_meta, 'creator', None),
                    "producer": getattr(doc_meta, 'producer', None),
                    "page_count": getattr(doc_meta, 'page_count', len(document.pages) if hasattr(document, 'pages') else None),
                    "language": getattr(doc_meta, 'language', None)
                })
            
            # Remove None values
            metadata = {k: v for k, v in metadata.items() if v is not None}
            
        except Exception as e:
            logger.error(f"Error extracting metadata: {str(e)}")
        
        return metadata
    
    def _extract_structure(self, docling_result) -> Dict[str, Any]:
        """
        Extract document structure (headings, sections, etc.)
        
        Args:
            docling_result: Docling conversion result
        
        Returns:
            Document structure
        """
        structure = {
            "headings": [],
            "sections": [],
            "outline": []
        }
        
        try:
            document = docling_result.document
            
            # Extract headings
            if hasattr(document, 'headings'):
                for heading in document.headings:
                    heading_data = {
                        "text": heading.text if hasattr(heading, 'text') else str(heading),
                        "level": heading.level if hasattr(heading, 'level') else 0,
                        "page": heading.page_number if hasattr(heading, 'page_number') else None
                    }
                    structure["headings"].append(heading_data)
            
            # Extract sections
            if hasattr(document, 'sections'):
                for section in document.sections:
                    section_data = {
                        "title": section.title if hasattr(section, 'title') else "",
                        "content": section.text if hasattr(section, 'text') else "",
                        "page_start": section.page_start if hasattr(section, 'page_start') else None,
                        "page_end": section.page_end if hasattr(section, 'page_end') else None
                    }
                    structure["sections"].append(section_data)
            
            # Build document outline from headings
            structure["outline"] = self._build_outline(structure["headings"])
            
        except Exception as e:
            logger.error(f"Error extracting structure: {str(e)}")
        
        return structure
    
    def _build_outline(self, headings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Build hierarchical outline from headings
        
        Args:
            headings: List of heading dictionaries
        
        Returns:
            Hierarchical outline
        """
        outline = []
        stack = []
        
        for heading in headings:
            level = heading.get("level", 0)
            
            # Create outline item
            item = {
                "text": heading.get("text", ""),
                "page": heading.get("page"),
                "children": []
            }
            
            # Find parent level
            while stack and stack[-1]["level"] >= level:
                stack.pop()
            
            # Add to parent or root
            if stack:
                stack[-1]["item"]["children"].append(item)
            else:
                outline.append(item)
            
            # Add to stack
            stack.append({"level": level, "item": item})
        
        return outline
    
    def _fallback_extraction(self, file_path: Path) -> Dict[str, Any]:
        """
        Fallback extraction method for when Docling fails
        
        Args:
            file_path: Path to document
        
        Returns:
            Basic extracted content
        """
        logger.warning(f"Using fallback extraction for {file_path}")
        
        content = {
            "text": "",
            "pages": [],
            "tables": [],
            "metadata": {
                "filename": file_path.name,
                "file_path": str(file_path),
                "file_size": file_path.stat().st_size,
                "file_type": file_path.suffix[1:]
            },
            "structure": {
                "headings": [],
                "sections": [],
                "outline": []
            },
            "processing_timestamp": datetime.now().isoformat()
        }
        
        try:
            # Try different extraction methods based on file type
            if file_path.suffix.lower() == '.pdf':
                content["text"] = self._extract_pdf_fallback(file_path)
            elif file_path.suffix.lower() in ['.txt', '.md']:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content["text"] = f.read()
            elif file_path.suffix.lower() in ['.docx', '.doc']:
                content["text"] = self._extract_docx_fallback(file_path)
            else:
                logger.error(f"Unsupported file type for fallback: {file_path.suffix}")
                
        except Exception as e:
            logger.error(f"Fallback extraction failed: {str(e)}")
        
        return content
    
    def _extract_pdf_fallback(self, file_path: Path) -> str:
        """
        Fallback PDF extraction using pypdf
        
        Args:
            file_path: Path to PDF
        
        Returns:
            Extracted text
        """
        try:
            import pypdf
            
            text = ""
            with open(file_path, 'rb') as f:
                reader = pypdf.PdfReader(f)
                for page_num, page in enumerate(reader.pages, 1):
                    page_text = page.extract_text()
                    text += f"\n--- Page {page_num} ---\n{page_text}"
            
            return text
            
        except Exception as e:
            logger.error(f"PDF fallback extraction failed: {str(e)}")
            return ""
    
    def _extract_docx_fallback(self, file_path: Path) -> str:
        """
        Fallback DOCX extraction
        
        Args:
            file_path: Path to DOCX
        
        Returns:
            Extracted text
        """
        try:
            from docx import Document
            
            doc = Document(file_path)
            text = ""
            
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            
            # Extract tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text += cell.text + "\t"
                    text += "\n"
            
            return text
            
        except Exception as e:
            logger.error(f"DOCX fallback extraction failed: {str(e)}")
            return ""
