"""
Core RAG Engine with Contextual Agentic RAG (Anthropic-style)
"""
import json
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import numpy as np

from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore
from sentence_transformers import CrossEncoder
from loguru import logger

from backend.core.contextual_rag import ContextualRAG
from backend.core.memory import ConversationMemory
from backend.core.citations import CitationHandler
from backend.agents.orchestrator import AgentOrchestrator
from backend.utils.database import Database
from backend.utils.phoenix_client import PhoenixClient
from backend.utils.ollama_client import OllamaClient

class RAGEngine:
    """
    Main RAG Engine implementing Contextual Agentic RAG
    with LlamaIndex, PGVector, and CrewAI agents
    """
    
    def __init__(
        self,
        database: Database,
        phoenix_client: PhoenixClient,
        ollama_client: OllamaClient,
        memory: ConversationMemory,
        embedding_model: str = "all-MiniLM-L6-v2",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        skip_agents: bool = False  # Skip agent initialization for indexing
    ):
        self.database = database
        self.phoenix_client = phoenix_client
        self.ollama_client = ollama_client
        self.memory = memory
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.agent_orchestrator = None

        # Initialize components
        self._initialize_embeddings(embedding_model)
        self._initialize_vector_store()
        self._initialize_reranker(reranker_model)
        self._initialize_contextual_rag()
        self._initialize_citation_handler()

        # Initialize agents lazily (not needed for indexing)
        if not skip_agents:
            self._initialize_agents()
        
        logger.info("RAG Engine initialized successfully")
    
    def _initialize_embeddings(self, model_name: str):
        """Initialize HuggingFace embeddings"""
        self.embed_model = HuggingFaceEmbedding(
            model_name=model_name,
            max_length=512,
            cache_folder="./models/embeddings"
        )
        logger.info(f"Initialized embeddings with {model_name}")
    
    def _initialize_vector_store(self):
        """Initialize PGVector store with LlamaIndex"""
        connection_string = self.database.get_connection_string()
        
        self.vector_store = PGVectorStore.from_params(
            database=self.database.config["database"],
            host=self.database.config["host"],
            password=self.database.config["password"],
            port=self.database.config["port"],
            user=self.database.config["user"],
            schema_name="rag",  # Use rag schema
            table_name="embeddings",  # Table name without schema prefix
            embed_dim=384  # Dimension for all-MiniLM-L6-v2
        )
        
        # Configure global Settings (replaces ServiceContext)
        Settings.embed_model = self.embed_model
        Settings.chunk_size = self.chunk_size
        Settings.chunk_overlap = self.chunk_overlap

        # Initialize vector index
        self.vector_index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store
        )
        
        logger.info("Initialized PGVector store with LlamaIndex")
    
    def _initialize_reranker(self, model_name: str):
        """Initialize cross-encoder for re-ranking"""
        self.reranker = CrossEncoder(
            model_name,
            max_length=512
        )
        logger.info(f"Initialized reranker with {model_name}")
    
    def _initialize_contextual_rag(self):
        """Initialize Contextual RAG component"""
        self.contextual_rag = ContextualRAG(
            embed_model=self.embed_model,
            ollama_client=self.ollama_client,
            phoenix_client=self.phoenix_client
        )
    
    def _initialize_citation_handler(self):
        """Initialize citation handler"""
        self.citation_handler = CitationHandler()
    
    def _initialize_agents(self):
        """Initialize CrewAI agent orchestrator"""
        self.agent_orchestrator = AgentOrchestrator(
            ollama_client=self.ollama_client,
            vector_index=self.vector_index,
            reranker=self.reranker,
            phoenix_client=self.phoenix_client
        )
    
    async def process_query(
        self,
        query: str,
        session_id: str,
        model: str = "llama3.2:latest",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stream: bool = False,
        top_k: int = 10,
        rerank_top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Process a query through the complete RAG pipeline
        
        Args:
            query: User query
            session_id: Session identifier for memory
            model: LLM model name
            temperature: Generation temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream response
            top_k: Number of documents to retrieve
            rerank_top_k: Number of documents after re-ranking
        
        Returns:
            Dict containing response and citations
        """
        try:
            with self.phoenix_client.trace_span("rag_pipeline", session_id) as span:
                span.set_attribute("query", query)
                span.set_attribute("model", model)
                
                # Step 1: Get conversation context
                context_messages = await self.memory.get_conversation(session_id, limit=10)
                span.set_attribute("context_messages", len(context_messages))
                
                # Step 2: Enhance query with contextual information using agentic endpoint
                enhanced_query = await self.contextual_rag.enhance_query(
                    query=query,
                    context=context_messages,
                    session_id=session_id
                )
                span.set_attribute("enhanced_query", enhanced_query)
                
                # Step 3: Retrieve relevant documents
                retriever = VectorIndexRetriever(
                    index=self.vector_index,
                    similarity_top_k=top_k
                )
                
                retrieved_nodes = retriever.retrieve(enhanced_query)
                retrieved_docs = [
                    {
                        "content": node.node.text,
                        "score": node.score,
                        "metadata": node.node.metadata
                    }
                    for node in retrieved_nodes
                ]
                span.set_attribute("retrieved_docs", len(retrieved_docs))
                
                # Step 4: Re-rank documents
                if retrieved_docs and self.reranker:
                    reranked_docs = self._rerank_documents(
                        query=enhanced_query,
                        documents=retrieved_docs,
                        top_k=rerank_top_k
                    )
                    span.set_attribute("reranked_docs", len(reranked_docs))
                else:
                    reranked_docs = retrieved_docs[:rerank_top_k]
                
                # Step 5: Generate contextual chunks for each document
                contextual_docs = await self.contextual_rag.create_contextual_chunks(
                    documents=reranked_docs,
                    query=enhanced_query
                )
                
                # Step 6: Use CrewAI agents to process query with agentic tracking
                agent_response = await self.agent_orchestrator.process_with_agents(
                    query=query,
                    enhanced_query=enhanced_query,
                    documents=contextual_docs,
                    context_messages=context_messages,
                    session_id=session_id,  # Pass session_id for agentic response tracking
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                
                # Step 7: Extract and format citations
                citations = self.citation_handler.extract_citations(
                    response=agent_response["response"],
                    documents=contextual_docs
                )
                
                # Step 8: Format final response
                final_response = {
                    "content": agent_response["response"],
                    "citations": citations,
                    "metadata": {
                        "session_id": session_id,
                        "model": model,
                        "documents_retrieved": len(retrieved_docs),
                        "documents_used": len(contextual_docs),
                        "agent_steps": agent_response.get("steps", [])
                    }
                }
                
                # Log to Phoenix
                self.phoenix_client.log_rag_completion(
                    session_id=session_id,
                    query=query,
                    response=final_response,
                    documents=contextual_docs
                )
                
                return final_response
                
        except Exception as e:
            logger.error(f"Error in RAG pipeline: {str(e)}")
            raise
    
    def _rerank_documents(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        Re-rank documents using cross-encoder
        
        Args:
            query: Query string
            documents: List of documents to re-rank
            top_k: Number of top documents to return
        
        Returns:
            Re-ranked documents
        """
        try:
            # Prepare pairs for cross-encoder
            pairs = [[query, doc["content"]] for doc in documents]
            
            # Get scores from cross-encoder
            scores = self.reranker.predict(pairs)
            
            # Sort documents by score
            doc_scores = list(zip(documents, scores))
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Get top-k documents and update scores
            reranked_docs = []
            for doc, score in doc_scores[:top_k]:
                doc["rerank_score"] = float(score)
                reranked_docs.append(doc)
            
            logger.info(f"Re-ranked {len(documents)} documents, returned top {top_k}")
            
            return reranked_docs
            
        except Exception as e:
            logger.error(f"Error in re-ranking: {str(e)}")
            return documents[:top_k]
    
    async def index_document(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Index a document into the vector store
        
        Args:
            file_path: Path to the document
            metadata: Additional metadata for the document
        
        Returns:
            Success status
        """
        try:
            from backend.indexer.docling_processor import DoclingProcessor
            from backend.indexer.chunking import ChunkingStrategy
            
            # Process document with Docling
            processor = DoclingProcessor()
            doc_content = processor.process_document(file_path)
            
            # Apply chunking strategy
            chunker = ChunkingStrategy(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
            chunks = chunker.create_semantic_chunks(doc_content)
            
            # Create LlamaIndex documents
            documents = []
            for i, chunk in enumerate(chunks):
                doc_metadata = {
                    "source": file_path,
                    "chunk_id": i,
                    "chunk_total": len(chunks),
                    **(metadata or {})
                }
                
                doc = Document(
                    text=chunk["text"],
                    metadata=doc_metadata
                )
                documents.append(doc)
            
            # Add documents to index
            for doc in documents:
                self.vector_index.insert(doc)
            
            logger.info(f"Successfully indexed {len(documents)} chunks from {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error indexing document: {str(e)}")
            return False
    
    async def evaluate_rag(
        self,
        test_queries: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """
        Evaluate RAG system using RAGAs
        
        Args:
            test_queries: List of test queries with expected answers
        
        Returns:
            Evaluation metrics
        """
        try:
            from backend.evaluator.main import RAGEvaluator
            
            evaluator = RAGEvaluator(
                rag_engine=self,
                phoenix_client=self.phoenix_client
            )
            
            metrics = await evaluator.evaluate(test_queries)
            
            logger.info(f"RAG evaluation completed: {metrics}")
            return metrics
            
        except Exception as e:
            logger.error(f"Error in RAG evaluation: {str(e)}")
            raise
