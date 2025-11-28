"""
Chunking Strategy Module
Implements semantic chunking for document processing
"""
from typing import List, Dict, Any, Optional
import re
import tiktoken
from loguru import logger

class ChunkingStrategy:
    """
    Implements various chunking strategies for document processing
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        min_chunk_size: int = 100
    ):
        """
        Initialize Chunking Strategy
        
        Args:
            chunk_size: Target size for chunks (in tokens)
            chunk_overlap: Overlap between chunks (in tokens)
            min_chunk_size: Minimum chunk size (in tokens)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        
        # Initialize tokenizer
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        logger.info(f"Chunking strategy initialized (size={chunk_size}, overlap={chunk_overlap})")
    
    def create_semantic_chunks(
        self,
        document: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Create semantic chunks from document
        
        Args:
            document: Processed document with text and structure
        
        Returns:
            List of chunk objects
        """
        try:
            text = document.get("text", "")
            structure = document.get("structure", {})
            metadata = document.get("metadata", {})
            
            # Try different chunking strategies based on document structure
            if structure.get("sections"):
                # Use section-based chunking
                chunks = self._chunk_by_sections(
                    text=text,
                    sections=structure["sections"],
                    metadata=metadata
                )
            elif structure.get("headings"):
                # Use heading-based chunking
                chunks = self._chunk_by_headings(
                    text=text,
                    headings=structure["headings"],
                    metadata=metadata
                )
            else:
                # Fallback to paragraph-based chunking
                chunks = self._chunk_by_paragraphs(
                    text=text,
                    metadata=metadata
                )
            
            # Ensure minimum chunk size and add overlap
            chunks = self._apply_overlap(chunks)
            
            # Add chunk metadata
            chunks = self._add_chunk_metadata(chunks, document)
            
            logger.info(f"Created {len(chunks)} semantic chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error creating semantic chunks: {str(e)}")
            # Fallback to simple chunking
            return self._simple_chunk(document.get("text", ""), document.get("metadata", {}))
    
    def _chunk_by_sections(
        self,
        text: str,
        sections: List[Dict[str, Any]],
        metadata: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Chunk document by sections
        
        Args:
            text: Document text
            sections: Document sections
            metadata: Document metadata
        
        Returns:
            List of chunks
        """
        chunks = []
        
        for section in sections:
            section_title = section.get("title", "")
            section_content = section.get("content", "")
            page_start = section.get("page_start")
            page_end = section.get("page_end")
            
            # Check token count
            tokens = self.tokenizer.encode(section_content)
            
            if len(tokens) <= self.chunk_size:
                # Section fits in one chunk
                chunks.append({
                    "text": section_content,
                    "section": section_title,
                    "page": page_start,
                    "token_count": len(tokens)
                })
            else:
                # Split section into multiple chunks
                section_chunks = self._split_text_into_chunks(
                    text=section_content,
                    chunk_size=self.chunk_size,
                    overlap=self.chunk_overlap
                )
                
                for i, chunk_text in enumerate(section_chunks):
                    chunks.append({
                        "text": chunk_text,
                        "section": section_title,
                        "page": page_start,
                        "section_part": i + 1,
                        "token_count": len(self.tokenizer.encode(chunk_text))
                    })
        
        return chunks
    
    def _chunk_by_headings(
        self,
        text: str,
        headings: List[Dict[str, Any]],
        metadata: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Chunk document by headings
        
        Args:
            text: Document text
            headings: Document headings
            metadata: Document metadata
        
        Returns:
            List of chunks
        """
        chunks = []
        
        # Sort headings by position in text
        sorted_headings = sorted(headings, key=lambda h: text.find(h.get("text", "")))
        
        for i, heading in enumerate(sorted_headings):
            heading_text = heading.get("text", "")
            heading_level = heading.get("level", 0)
            page = heading.get("page")
            
            # Find content between this heading and next
            start_pos = text.find(heading_text)
            if start_pos == -1:
                continue
            
            if i < len(sorted_headings) - 1:
                next_heading = sorted_headings[i + 1]
                end_pos = text.find(next_heading.get("text", ""))
            else:
                end_pos = len(text)
            
            content = text[start_pos:end_pos].strip()
            
            # Check token count
            tokens = self.tokenizer.encode(content)
            
            if len(tokens) <= self.chunk_size:
                chunks.append({
                    "text": content,
                    "heading": heading_text,
                    "heading_level": heading_level,
                    "page": page,
                    "token_count": len(tokens)
                })
            else:
                # Split into multiple chunks
                content_chunks = self._split_text_into_chunks(
                    text=content,
                    chunk_size=self.chunk_size,
                    overlap=self.chunk_overlap
                )
                
                for j, chunk_text in enumerate(content_chunks):
                    chunks.append({
                        "text": chunk_text,
                        "heading": heading_text,
                        "heading_level": heading_level,
                        "page": page,
                        "part": j + 1,
                        "token_count": len(self.tokenizer.encode(chunk_text))
                    })
        
        return chunks
    
    def _chunk_by_paragraphs(
        self,
        text: str,
        metadata: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Chunk document by paragraphs
        
        Args:
            text: Document text
            metadata: Document metadata
        
        Returns:
            List of chunks
        """
        # Split by double newlines (paragraphs)
        paragraphs = re.split(r'\n\s*\n', text)
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_tokens = len(self.tokenizer.encode(para))
            
            # Check if adding this paragraph would exceed chunk size
            if current_tokens + para_tokens > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = "\n\n".join(current_chunk)
                chunks.append({
                    "text": chunk_text,
                    "token_count": current_tokens
                })
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0 and chunks:
                    # Include last part of previous chunk
                    overlap_text = self._get_overlap_text(current_chunk, self.chunk_overlap)
                    current_chunk = [overlap_text, para]
                    current_tokens = len(self.tokenizer.encode("\n\n".join(current_chunk)))
                else:
                    current_chunk = [para]
                    current_tokens = para_tokens
            else:
                current_chunk.append(para)
                current_tokens += para_tokens
        
        # Add final chunk
        if current_chunk:
            chunk_text = "\n\n".join(current_chunk)
            chunks.append({
                "text": chunk_text,
                "token_count": current_tokens
            })
        
        return chunks
    
    def _split_text_into_chunks(
        self,
        text: str,
        chunk_size: int,
        overlap: int
    ) -> List[str]:
        """
        Split text into chunks of specified size
        
        Args:
            text: Text to split
            chunk_size: Size of each chunk (in tokens)
            overlap: Overlap between chunks (in tokens)
        
        Returns:
            List of text chunks
        """
        tokens = self.tokenizer.encode(text)
        chunks = []
        
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            chunks.append(chunk_text)
            
            # Move start position considering overlap
            start = end - overlap if overlap > 0 else end
        
        return chunks
    
    def _apply_overlap(
        self,
        chunks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Apply overlap between chunks
        
        Args:
            chunks: List of chunks
        
        Returns:
            Chunks with overlap applied
        """
        if self.chunk_overlap <= 0 or len(chunks) <= 1:
            return chunks
        
        overlapped_chunks = []
        
        for i, chunk in enumerate(chunks):
            if i == 0:
                # First chunk - add overlap from next
                if i + 1 < len(chunks):
                    next_text = chunks[i + 1]["text"]
                    overlap_text = self._get_text_start(next_text, self.chunk_overlap)
                    chunk["text"] = chunk["text"] + "\n\n[...]\n\n" + overlap_text
                
            elif i == len(chunks) - 1:
                # Last chunk - add overlap from previous
                prev_text = chunks[i - 1]["text"]
                overlap_text = self._get_text_end(prev_text, self.chunk_overlap)
                chunk["text"] = overlap_text + "\n\n[...]\n\n" + chunk["text"]
                
            else:
                # Middle chunks - add overlap from both
                prev_text = chunks[i - 1]["text"]
                next_text = chunks[i + 1]["text"]
                
                prev_overlap = self._get_text_end(prev_text, self.chunk_overlap // 2)
                next_overlap = self._get_text_start(next_text, self.chunk_overlap // 2)
                
                chunk["text"] = (
                    prev_overlap + "\n\n[...]\n\n" + 
                    chunk["text"] + "\n\n[...]\n\n" + 
                    next_overlap
                )
            
            overlapped_chunks.append(chunk)
        
        return overlapped_chunks
    
    def _get_overlap_text(
        self,
        paragraphs: List[str],
        overlap_tokens: int
    ) -> str:
        """
        Get overlap text from paragraphs
        
        Args:
            paragraphs: List of paragraphs
            overlap_tokens: Number of overlap tokens
        
        Returns:
            Overlap text
        """
        overlap_text = ""
        tokens_added = 0
        
        for para in reversed(paragraphs):
            para_tokens = len(self.tokenizer.encode(para))
            if tokens_added + para_tokens <= overlap_tokens:
                overlap_text = para + "\n\n" + overlap_text
                tokens_added += para_tokens
            else:
                break
        
        return overlap_text.strip()
    
    def _get_text_start(self, text: str, num_tokens: int) -> str:
        """
        Get start of text with specified token count
        
        Args:
            text: Input text
            num_tokens: Number of tokens to extract
        
        Returns:
            Text snippet
        """
        tokens = self.tokenizer.encode(text)
        snippet_tokens = tokens[:num_tokens]
        return self.tokenizer.decode(snippet_tokens)
    
    def _get_text_end(self, text: str, num_tokens: int) -> str:
        """
        Get end of text with specified token count
        
        Args:
            text: Input text
            num_tokens: Number of tokens to extract
        
        Returns:
            Text snippet
        """
        tokens = self.tokenizer.encode(text)
        snippet_tokens = tokens[-num_tokens:]
        return self.tokenizer.decode(snippet_tokens)
    
    def _add_chunk_metadata(
        self,
        chunks: List[Dict[str, Any]],
        document: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Add metadata to chunks
        
        Args:
            chunks: List of chunks
            document: Original document
        
        Returns:
            Chunks with metadata
        """
        doc_metadata = document.get("metadata", {})
        
        for i, chunk in enumerate(chunks):
            chunk["chunk_id"] = i
            chunk["total_chunks"] = len(chunks)
            chunk["source"] = doc_metadata.get("filename", "Unknown")
            chunk["source_type"] = doc_metadata.get("file_type", "Unknown")
            chunk["created_at"] = document.get("processing_timestamp")
            
            # Add document metadata
            for key, value in doc_metadata.items():
                if key not in chunk:
                    chunk[f"doc_{key}"] = value
        
        return chunks
    
    def _simple_chunk(
        self,
        text: str,
        metadata: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Simple fallback chunking
        
        Args:
            text: Text to chunk
            metadata: Document metadata
        
        Returns:
            List of simple chunks
        """
        chunks = []
        
        text_chunks = self._split_text_into_chunks(
            text=text,
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap
        )
        
        for i, chunk_text in enumerate(text_chunks):
            chunks.append({
                "text": chunk_text,
                "chunk_id": i,
                "total_chunks": len(text_chunks),
                "token_count": len(self.tokenizer.encode(chunk_text)),
                "source": metadata.get("filename", "Unknown")
            })
        
        return chunks
