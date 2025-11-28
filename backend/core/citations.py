"""
Citation Handler for RAG System
Manages extraction and formatting of citations from documents
"""
import re
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from loguru import logger

class CitationHandler:
    """
    Handles citation extraction, formatting, and management
    """
    
    def __init__(self):
        """Initialize Citation Handler"""
        self.citation_pattern = re.compile(r'\[(\d+)\]')
        logger.info("Citation Handler initialized")
    
    def extract_citations(
        self,
        response: str,
        documents: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Extract and format citations from response text
        
        Args:
            response: Generated response text
            documents: Source documents
        
        Returns:
            List of formatted citations
        """
        try:
            # Find all citation markers in response
            citation_markers = self.citation_pattern.findall(response)
            
            citations = []
            seen_ids = set()
            
            for marker in citation_markers:
                citation_id = int(marker)
                
                # Skip if already processed
                if citation_id in seen_ids:
                    continue
                
                seen_ids.add(citation_id)
                
                # Get corresponding document (0-indexed)
                doc_index = citation_id - 1
                
                if 0 <= doc_index < len(documents):
                    doc = documents[doc_index]
                    
                    # Extract citation info
                    citation = self._create_citation(
                        citation_id=str(citation_id),
                        document=doc,
                        response_text=response
                    )
                    
                    citations.append(citation)
                else:
                    logger.warning(f"Citation [{citation_id}] references non-existent document")
            
            # Sort citations by ID
            citations.sort(key=lambda x: int(x["id"]))
            
            logger.debug(f"Extracted {len(citations)} citations from response")
            return citations
            
        except Exception as e:
            logger.error(f"Error extracting citations: {str(e)}")
            return []
    
    def _create_citation(
        self,
        citation_id: str,
        document: Dict[str, Any],
        response_text: str
    ) -> Dict[str, Any]:
        """
        Create a formatted citation object
        
        Args:
            citation_id: Citation ID
            document: Source document
            response_text: Full response text
        
        Returns:
            Formatted citation
        """
        metadata = document.get("metadata", {})
        
        # Extract relevant text snippet
        snippet = self._extract_relevant_snippet(
            document.get("content", ""),
            response_text,
            citation_id
        )
        
        citation = {
            "id": citation_id,
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page"),
            "text": snippet,
            "score": document.get("rerank_score", document.get("score", 0.0))
        }
        
        # Add additional metadata if available
        if "section" in metadata:
            citation["section"] = metadata["section"]
        
        if "chunk_id" in metadata:
            citation["chunk_id"] = metadata["chunk_id"]
        
        return citation
    
    def _extract_relevant_snippet(
        self,
        doc_content: str,
        response_text: str,
        citation_id: str,
        max_length: int = 200
    ) -> str:
        """
        Extract the most relevant snippet from document
        
        Args:
            doc_content: Document content
            response_text: Response text
            citation_id: Citation ID
            max_length: Maximum snippet length
        
        Returns:
            Relevant text snippet
        """
        try:
            # Find sentences around the citation in response
            pattern = rf'([^.!?]*\[{citation_id}\][^.!?]*[.!?])'
            matches = re.findall(pattern, response_text)
            
            if matches:
                # Get the referenced content
                referenced = matches[0].replace(f"[{citation_id}]", "").strip()
                
                # Find similar content in document
                snippet = self._find_similar_content(
                    doc_content,
                    referenced,
                    max_length
                )
                
                if snippet:
                    return snippet
            
            # Fallback to beginning of document
            if len(doc_content) > max_length:
                return doc_content[:max_length] + "..."
            else:
                return doc_content
                
        except Exception as e:
            logger.error(f"Error extracting snippet: {str(e)}")
            return doc_content[:max_length] if len(doc_content) > max_length else doc_content
    
    def _find_similar_content(
        self,
        doc_content: str,
        referenced_text: str,
        max_length: int
    ) -> Optional[str]:
        """
        Find content in document similar to referenced text
        
        Args:
            doc_content: Document content
            referenced_text: Text referenced in response
            max_length: Maximum snippet length
        
        Returns:
            Similar content snippet
        """
        try:
            # Simple keyword-based search
            keywords = self._extract_keywords(referenced_text)
            
            if not keywords:
                return None
            
            # Split document into sentences
            sentences = re.split(r'[.!?]+', doc_content)
            
            # Score sentences by keyword overlap
            scored_sentences = []
            for i, sentence in enumerate(sentences):
                score = sum(1 for keyword in keywords if keyword.lower() in sentence.lower())
                if score > 0:
                    scored_sentences.append((score, i, sentence))
            
            if not scored_sentences:
                return None
            
            # Sort by score
            scored_sentences.sort(key=lambda x: x[0], reverse=True)
            
            # Get best sentence and surrounding context
            best_idx = scored_sentences[0][1]
            
            # Get surrounding sentences
            start_idx = max(0, best_idx - 1)
            end_idx = min(len(sentences), best_idx + 2)
            
            snippet = ". ".join(sentences[start_idx:end_idx]).strip()
            
            if len(snippet) > max_length:
                snippet = snippet[:max_length] + "..."
            
            return snippet
            
        except Exception as e:
            logger.error(f"Error finding similar content: {str(e)}")
            return None
    
    def _extract_keywords(self, text: str, max_keywords: int = 5) -> List[str]:
        """
        Extract keywords from text
        
        Args:
            text: Input text
            max_keywords: Maximum keywords to extract
        
        Returns:
            List of keywords
        """
        # Remove common words
        stopwords = {
            "the", "is", "at", "which", "on", "a", "an", "and", "or", "but",
            "in", "with", "to", "for", "of", "as", "by", "that", "this",
            "it", "from", "be", "are", "was", "were", "been"
        }
        
        # Extract words
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        
        # Filter and get unique keywords
        keywords = []
        seen = set()
        
        for word in words:
            if word not in stopwords and word not in seen:
                keywords.append(word)
                seen.add(word)
                
                if len(keywords) >= max_keywords:
                    break
        
        return keywords
    
    def add_citations_to_response(
        self,
        response: str,
        documents: List[Dict[str, Any]],
        threshold: float = 0.5
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Automatically add citations to response based on content similarity
        
        Args:
            response: Original response without citations
            documents: Source documents
            threshold: Similarity threshold for citation
        
        Returns:
            Response with citations and citation list
        """
        try:
            # Split response into sentences
            sentences = re.split(r'([.!?]+)', response)
            
            cited_response = []
            citations = []
            citation_map = {}
            
            for i in range(0, len(sentences), 2):
                if i >= len(sentences):
                    break
                
                sentence = sentences[i]
                punctuation = sentences[i + 1] if i + 1 < len(sentences) else ""
                
                # Skip empty sentences
                if not sentence.strip():
                    cited_response.append(sentence + punctuation)
                    continue
                
                # Find relevant documents for this sentence
                relevant_docs = self._find_relevant_documents(
                    sentence,
                    documents,
                    threshold
                )
                
                if relevant_docs:
                    # Add citations
                    citation_ids = []
                    
                    for doc in relevant_docs:
                        # Check if document already cited
                        doc_key = f"{doc.get('metadata', {}).get('source', '')}_{doc.get('metadata', {}).get('chunk_id', '')}"
                        
                        if doc_key not in citation_map:
                            # Create new citation
                            citation_id = len(citation_map) + 1
                            citation_map[doc_key] = citation_id
                            
                            citations.append(self._create_citation(
                                citation_id=str(citation_id),
                                document=doc,
                                response_text=sentence
                            ))
                        
                        citation_ids.append(citation_map[doc_key])
                    
                    # Add citation markers to sentence
                    citation_markers = " ".join([f"[{cid}]" for cid in citation_ids])
                    cited_response.append(f"{sentence} {citation_markers}{punctuation}")
                else:
                    cited_response.append(sentence + punctuation)
            
            final_response = "".join(cited_response)
            
            logger.debug(f"Added {len(citations)} citations to response")
            return final_response, citations
            
        except Exception as e:
            logger.error(f"Error adding citations to response: {str(e)}")
            return response, []
    
    def _find_relevant_documents(
        self,
        sentence: str,
        documents: List[Dict[str, Any]],
        threshold: float
    ) -> List[Dict[str, Any]]:
        """
        Find documents relevant to a sentence
        
        Args:
            sentence: Sentence to match
            documents: Available documents
            threshold: Relevance threshold
        
        Returns:
            Relevant documents
        """
        relevant = []
        
        # Extract keywords from sentence
        keywords = self._extract_keywords(sentence)
        
        if not keywords:
            return relevant
        
        for doc in documents:
            content = doc.get("content", "").lower()
            
            # Calculate keyword overlap score
            score = sum(1 for keyword in keywords if keyword in content) / len(keywords)
            
            if score >= threshold:
                relevant.append(doc)
        
        return relevant
    
    def format_citations_for_display(
        self,
        citations: List[Dict[str, Any]]
    ) -> str:
        """
        Format citations for display
        
        Args:
            citations: List of citations
        
        Returns:
            Formatted citations text
        """
        if not citations:
            return ""
        
        formatted = ["### References"]
        
        for citation in citations:
            source = citation.get("source", "Unknown")
            page = citation.get("page")
            text = citation.get("text", "")
            
            # Format citation
            citation_text = f"[{citation['id']}] {source}"
            
            if page:
                citation_text += f", Page {page}"
            
            if text:
                citation_text += f"\n    {text[:150]}..."
            
            formatted.append(citation_text)
        
        return "\n\n".join(formatted)
