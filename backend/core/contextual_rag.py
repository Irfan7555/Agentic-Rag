"""
Contextual Agentic RAG Implementation (Anthropic-style)
This module implements contextual chunk generation and query enhancement
"""
import asyncio
from typing import List, Dict, Any, Optional
from datetime import datetime
import numpy as np
from loguru import logger

from backend.utils.ollama_client import OllamaClient
from backend.utils.phoenix_client import PhoenixClient

class ContextualRAG:
    """
    Implements Anthropic-style Contextual RAG with:
    - Query enhancement with context
    - Contextual chunk generation
    - Document-aware embeddings
    """
    
    def __init__(
        self,
        embed_model,
        ollama_client: OllamaClient,
        phoenix_client: PhoenixClient
    ):
        self.embed_model = embed_model
        self.ollama_client = ollama_client
        self.phoenix_client = phoenix_client
        
        # Load prompts from Phoenix
        self._load_prompts()
    
    def _load_prompts(self):
        """Load prompts from Phoenix for contextual generation"""
        self.prompts = {
            "query_enhancement": self.phoenix_client.get_prompt("query_enhancement"),
            "contextual_chunk": self.phoenix_client.get_prompt("contextual_chunk"),
            "document_summary": self.phoenix_client.get_prompt("document_summary")
        }
    
    async def enhance_query(
        self,
        query: str,
        context: List[Dict[str, str]],
        session_id: str = "default"
    ) -> str:
        """
        Enhance query with conversation context using agentic endpoint

        Args:
            query: Original user query
            context: Conversation history
            session_id: Session ID for agentic tracking

        Returns:
            Enhanced query with context
        """
        try:
            with self.phoenix_client.trace_span("query_enhancement") as span:
                span.set_attribute("original_query", query)
                span.set_attribute("context_length", len(context))

                # Format conversation context
                context_str = self._format_conversation_context(context)

                # Create messages for agentic endpoint
                messages = [
                    {"role": "system", "content": self.prompts.get("query_enhancement", "Enhance the query with context")},
                    {"role": "user", "content": f"Context: {context_str}\n\nQuery: {query}\n\nEnhanced Query:"}
                ]

                # Generate enhanced query using chat completion
                result = await self.ollama_client.chat_completion(
                    messages=messages,
                    temperature=0.3,
                    max_tokens=200
                )
                
                # Extract content
                enhanced_query = ""
                if "choices" in result and len(result["choices"]) > 0:
                    enhanced_query = result["choices"][0]["message"]["content"].strip()
                
                span.set_attribute("enhanced_query", enhanced_query)
                
                # If enhancement failed, return original query
                if not enhanced_query or len(enhanced_query) < len(query) * 0.5:
                    logger.warning("Query enhancement produced invalid result, using original")
                    return query
                
                logger.info(f"Enhanced query from '{query[:50]}...' to '{enhanced_query[:50]}...'")
                return enhanced_query
                
        except Exception as e:
            logger.error(f"Error enhancing query: {str(e)}")
            return query
    
    async def create_contextual_chunks(
        self,
        documents: List[Dict[str, Any]],
        query: str
    ) -> List[Dict[str, Any]]:
        """
        Create contextual chunks for documents (Anthropic-style)
        
        Args:
            documents: List of documents with content and metadata
            query: User query for context
        
        Returns:
            Documents with contextual chunks
        """
        try:
            with self.phoenix_client.trace_span("contextual_chunking") as span:
                span.set_attribute("num_documents", len(documents))
                
                contextual_docs = []
                
                for doc in documents:
                    # Generate document summary if not present
                    if "summary" not in doc:
                        doc["summary"] = await self._generate_document_summary(doc["content"])
                    
                    # Create contextual representation
                    contextual_chunk = await self._create_contextual_chunk(
                        chunk_content=doc["content"],
                        document_summary=doc["summary"],
                        query=query,
                        metadata=doc.get("metadata", {})
                    )
                    
                    # Add contextual information to document
                    doc["contextual_content"] = contextual_chunk
                    doc["contextual_embedding"] = await self._generate_contextual_embedding(
                        contextual_chunk
                    )
                    
                    contextual_docs.append(doc)
                
                span.set_attribute("contextual_docs_created", len(contextual_docs))
                logger.info(f"Created {len(contextual_docs)} contextual chunks")
                
                return contextual_docs
                
        except Exception as e:
            logger.error(f"Error creating contextual chunks: {str(e)}")
            return documents
    
    async def _generate_document_summary(self, content: str) -> str:
        """
        Generate a summary of the document
        
        Args:
            content: Document content
        
        Returns:
            Document summary
        """
        try:
            # Truncate content if too long
            max_content_length = 2000
            if len(content) > max_content_length:
                content = content[:max_content_length] + "..."
            
            # Create messages for agentic endpoint
            messages = [
                {"role": "system", "content": self.prompts.get("document_summary", "Summarize this document")},
                {"role": "user", "content": f"Document Content:\n{content}\n\nSummary:"}
            ]

            result = await self.ollama_client.chat_completion(
                messages=messages,
                temperature=0.5,
                max_tokens=150
            )
            
            summary = ""
            if "choices" in result and len(result["choices"]) > 0:
                summary = result["choices"][0]["message"]["content"].strip()
            
            return summary or "Document summary unavailable"
            
        except Exception as e:
            logger.error(f"Error generating document summary: {str(e)}")
            return "Document summary unavailable"
    
    async def _create_contextual_chunk(
        self,
        chunk_content: str,
        document_summary: str,
        query: str,
        metadata: Dict[str, Any]
    ) -> str:
        """
        Create a contextual representation of a chunk
        
        Args:
            chunk_content: Original chunk content
            document_summary: Summary of the parent document
            query: User query
            metadata: Chunk metadata
        
        Returns:
            Contextual chunk content
        """
        try:
            # Create messages for agentic endpoint
            contextual_prompt = self.prompts.get("contextual_chunk", "Create contextual representation")
            messages = [
                {"role": "system", "content": contextual_prompt},
                {"role": "user", "content": f"Document Summary: {document_summary}\n\nChunk: {chunk_content}\n\nQuery: {query}\n\nSource: {metadata.get('source', 'Unknown')}\n\nContextual Representation:"}
            ]

            # Generate contextual representation using chat completion
            result = await self.ollama_client.chat_completion(
                messages=messages,
                temperature=0.3,
                max_tokens=500
            )
            
            contextual_content = ""
            if "choices" in result and len(result["choices"]) > 0:
                contextual_content = result["choices"][0]["message"]["content"].strip()
            
            # Fallback to original content if generation fails
            if not contextual_content:
                return chunk_content
            
            # Combine original and contextual content
            return f"{contextual_content}\n\n---Original Content---\n{chunk_content}"
            
        except Exception as e:
            logger.error(f"Error creating contextual chunk: {str(e)}")
            return chunk_content
    
    async def _generate_contextual_embedding(self, content: str) -> np.ndarray:
        """
        Generate embedding for contextual content
        
        Args:
            content: Contextual content
        
        Returns:
            Embedding vector
        """
        try:
            # Generate embedding using the embed model
            embedding = self.embed_model.get_text_embedding(content)
            return np.array(embedding)
            
        except Exception as e:
            logger.error(f"Error generating contextual embedding: {str(e)}")
            return np.zeros(384)  # Return zero vector on error
    
    def _format_conversation_context(self, context: List[Dict[str, str]]) -> str:
        """
        Format conversation history for prompt
        
        Args:
            context: List of conversation messages
        
        Returns:
            Formatted context string
        """
        if not context:
            return "No previous context"
        
        formatted = []
        for msg in context[-5:]:  # Last 5 messages
            role = msg.get("role", "unknown").capitalize()
            content = msg.get("content", "")
            formatted.append(f"{role}: {content}")
        
        return "\n".join(formatted)
    
    async def rerank_with_context(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        context: List[Dict[str, str]]
    ) -> List[Dict[str, Any]]:
        """
        Re-rank documents considering conversation context
        
        Args:
            query: User query
            documents: Documents to re-rank
            context: Conversation context
        
        Returns:
            Re-ranked documents
        """
        try:
            # Generate query embedding with context
            enhanced_query = await self.enhance_query(query, context)
            query_embedding = np.array(
                self.embed_model.get_text_embedding(enhanced_query)
            )
            
            # Calculate contextual scores
            for doc in documents:
                if "contextual_embedding" in doc:
                    # Calculate cosine similarity
                    doc_embedding = doc["contextual_embedding"]
                    similarity = np.dot(query_embedding, doc_embedding) / (
                        np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
                    )
                    doc["contextual_score"] = float(similarity)
                else:
                    doc["contextual_score"] = doc.get("score", 0.0)
            
            # Sort by contextual score
            documents.sort(key=lambda x: x.get("contextual_score", 0), reverse=True)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error in contextual re-ranking: {str(e)}")
            return documents
