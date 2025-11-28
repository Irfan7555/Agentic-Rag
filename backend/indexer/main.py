"""
Document Indexer - Console Application for Document Processing
Uses Docling for document processing and LlamaIndex for indexing
"""
import os
import sys
import argparse
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from tqdm import tqdm
from loguru import logger

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.indexer.docling_processor import DoclingProcessor
from backend.indexer.chunking import ChunkingStrategy
from backend.utils.database import Database
from backend.utils.phoenix_client import PhoenixClient
from backend.core.rag_engine import RAGEngine
from backend.core.memory import ConversationMemory
from backend.utils.ollama_client import OllamaClient

# Configure logging
logger.add("logs/indexer.log", rotation="10 MB", retention="7 days", level="INFO")

class DocumentIndexer:
    """
    Main document indexer application
    """
    
    def __init__(
        self,
        database: Database = None,
        phoenix_client: PhoenixClient = None,
        chunk_size: int = 512,
        chunk_overlap: int = 128
    ):
        """
        Initialize Document Indexer
        
        Args:
            database: Database instance
            phoenix_client: Phoenix client instance
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.database = database or Database()
        self.phoenix_client = phoenix_client or PhoenixClient()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize components
        self.docling_processor = DoclingProcessor()
        self.chunking_strategy = ChunkingStrategy(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # Initialize RAG engine
        self.ollama_client = OllamaClient()
        self.memory = ConversationMemory()
        
        self.rag_engine = None
        
        logger.info(f"Document Indexer initialized (chunk_size={chunk_size}, overlap={chunk_overlap})")
    
    async def initialize(self):
        """Initialize async components"""
        await self.database.init()
        
        self.rag_engine = RAGEngine(
            database=self.database,
            phoenix_client=self.phoenix_client,
            ollama_client=self.ollama_client,
            memory=self.memory,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            skip_agents=True  # Agents not needed for indexing
        )
        
        logger.info("Async components initialized")
    
    async def index_document(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Index a single document
        
        Args:
            file_path: Path to the document
            metadata: Additional metadata
        
        Returns:
            Indexing results
        """
        start_time = datetime.now()
        file_path = Path(file_path)
        
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return {
                "status": "error",
                "message": f"File not found: {file_path}"
            }
        
        logger.info(f"Starting indexing of: {file_path}")
        
        try:
            with self.phoenix_client.trace_span("document_indexing", str(file_path)) as span:
                span.set_attribute("file_path", str(file_path))
                span.set_attribute("file_size", file_path.stat().st_size)
                
                # Step 1: Process document with Docling
                logger.info("Processing document with Docling...")
                doc_content = self.docling_processor.process_document(str(file_path))
                span.set_attribute("extracted_text_length", len(doc_content.get("text", "")))
                
                # Step 2: Apply chunking strategy
                logger.info("Applying semantic chunking strategy...")
                chunks = self.chunking_strategy.create_semantic_chunks(doc_content)
                span.set_attribute("num_chunks", len(chunks))
                
                # Step 3: Generate embeddings and store
                logger.info(f"Indexing {len(chunks)} chunks...")
                indexed_count = 0
                
                with tqdm(total=len(chunks), desc="Indexing chunks") as pbar:
                    for i, chunk in enumerate(chunks):
                        # Prepare chunk metadata
                        chunk_metadata = {
                            "source": str(file_path),
                            "source_type": file_path.suffix[1:],
                            "chunk_id": i,
                            "chunk_total": len(chunks),
                            "page": chunk.get("page"),
                            "section": chunk.get("section"),
                            "timestamp": datetime.now().isoformat(),
                            **(metadata or {})
                        }
                        
                        # Index chunk using RAG engine
                        success = await self._index_chunk(
                            chunk_text=chunk["text"],
                            chunk_metadata=chunk_metadata
                        )
                        
                        if success:
                            indexed_count += 1
                        
                        pbar.update(1)
                
                # Calculate statistics
                duration = (datetime.now() - start_time).total_seconds()
                
                result = {
                    "status": "success",
                    "file_path": str(file_path),
                    "file_size": file_path.stat().st_size,
                    "chunks_created": len(chunks),
                    "chunks_indexed": indexed_count,
                    "duration_seconds": duration,
                    "metadata": doc_content.get("metadata", {})
                }
                
                span.set_attribute("chunks_indexed", indexed_count)
                span.set_attribute("duration_seconds", duration)
                
                # Log to Phoenix
                self.phoenix_client.log_indexing_event(result)
                
                logger.info(f"Successfully indexed {file_path}: {indexed_count}/{len(chunks)} chunks in {duration:.2f}s")
                
                return result
                
        except Exception as e:
            logger.error(f"Error indexing document: {str(e)}")
            return {
                "status": "error",
                "message": str(e),
                "file_path": str(file_path)
            }
    
    async def _index_chunk(
        self,
        chunk_text: str,
        chunk_metadata: Dict[str, Any]
    ) -> bool:
        """
        Index a single chunk

        Args:
            chunk_text: Chunk text
            chunk_metadata: Chunk metadata

        Returns:
            Success status
        """
        try:
            from llama_index.core import Document
            from llama_index.core.schema import TextNode
            import uuid

            # Create a TextNode (more direct than Document)
            node = TextNode(
                text=chunk_text,
                metadata=chunk_metadata,
                id_=str(uuid.uuid4())
            )

            # Generate embedding for the node
            embedding = self.rag_engine.embed_model.get_text_embedding(chunk_text)
            node.embedding = embedding

            # Insert directly using vector_store.add()
            self.rag_engine.vector_store.add([node])
            logger.debug(f"Successfully indexed chunk with ID: {node.id_}")

            return True

        except Exception as e:
            logger.error(f"Error indexing chunk: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    async def index_directory(
        self,
        directory_path: str,
        file_extensions: List[str] = None,
        recursive: bool = True
    ) -> Dict[str, Any]:
        """
        Index all documents in a directory
        
        Args:
            directory_path: Path to directory
            file_extensions: File extensions to process (default: all supported)
            recursive: Whether to process subdirectories
        
        Returns:
            Indexing results
        """
        directory_path = Path(directory_path)
        
        if not directory_path.exists() or not directory_path.is_dir():
            logger.error(f"Directory not found: {directory_path}")
            return {
                "status": "error",
                "message": f"Directory not found: {directory_path}"
            }
        
        # Default supported extensions
        if file_extensions is None:
            file_extensions = [".pdf", ".docx", ".txt", ".md", ".html"]
        
        # Find all files
        files = []
        if recursive:
            for ext in file_extensions:
                files.extend(directory_path.rglob(f"*{ext}"))
        else:
            for ext in file_extensions:
                files.extend(directory_path.glob(f"*{ext}"))
        
        logger.info(f"Found {len(files)} files to index in {directory_path}")
        
        # Index each file
        results = {
            "status": "success",
            "directory": str(directory_path),
            "files_processed": [],
            "files_failed": [],
            "total_chunks": 0,
            "total_duration": 0
        }
        
        for file_path in files:
            logger.info(f"Indexing {file_path}...")
            
            result = await self.index_document(str(file_path))
            
            if result["status"] == "success":
                results["files_processed"].append(str(file_path))
                results["total_chunks"] += result.get("chunks_indexed", 0)
                results["total_duration"] += result.get("duration_seconds", 0)
            else:
                results["files_failed"].append({
                    "file": str(file_path),
                    "error": result.get("message", "Unknown error")
                })
        
        logger.info(f"Directory indexing complete: {len(results['files_processed'])} succeeded, {len(results['files_failed'])} failed")
        
        return results
    
    async def cleanup(self):
        """Cleanup resources"""
        await self.database.close()
        await self.ollama_client.close()

async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Document Indexer for Agentic RAG System"
    )
    
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to document or directory to index"
    )
    
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Recursively index subdirectories"
    )
    
    parser.add_argument(
        "--extensions",
        "-e",
        nargs="+",
        help="File extensions to process (e.g., .pdf .docx)"
    )
    
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Chunk size for text splitting (default: 512)"
    )
    
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=128,
        help="Chunk overlap for text splitting (default: 128)"
    )
    
    parser.add_argument(
        "--metadata",
        "-m",
        type=str,
        help="JSON string with additional metadata"
    )
    
    args = parser.parse_args()
    
    # Parse metadata if provided
    metadata = None
    if args.metadata:
        import json
        try:
            metadata = json.loads(args.metadata)
        except json.JSONDecodeError:
            logger.error(f"Invalid metadata JSON: {args.metadata}")
            sys.exit(1)
    
    # Initialize indexer
    indexer = DocumentIndexer(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    )
    
    try:
        # Initialize async components
        await indexer.initialize()
        
        # Determine if input is file or directory
        input_path = Path(args.input)
        
        if input_path.is_file():
            # Index single file
            result = await indexer.index_document(
                file_path=str(input_path),
                metadata=metadata
            )
        elif input_path.is_dir():
            # Index directory
            result = await indexer.index_directory(
                directory_path=str(input_path),
                file_extensions=args.extensions,
                recursive=args.recursive
            )
        else:
            logger.error(f"Invalid input path: {input_path}")
            sys.exit(1)
        
        # Print results
        import json
        print("\n" + "="*50)
        print("INDEXING RESULTS")
        print("="*50)
        print(json.dumps(result, indent=2))
        
        # Cleanup
        await indexer.cleanup()
        
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        await indexer.cleanup()
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
