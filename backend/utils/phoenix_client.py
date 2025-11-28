"""
Arize Phoenix Client for Observability and Prompt Management
"""
import os
import json
from typing import Dict, Any, List, Optional
from datetime import datetime
from contextlib import contextmanager
import requests
from loguru import logger

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
import phoenix.trace

class PhoenixClient:
    """
    Client for Arize Phoenix integration
    Handles prompt management, tracing, and observability
    """
    
    def __init__(self, base_url: str = None, api_key: str = None):
        """
        Initialize Phoenix client
        
        Args:
            base_url: Phoenix server URL
            api_key: API key for Phoenix
        """
        self.base_url = base_url or os.getenv("PHOENIX_URL", "http://localhost:6006")
        self.api_key = api_key or os.getenv("PHOENIX_API_KEY", "")
        self.grpc_url = os.getenv("PHOENIX_GRPC_URL", "localhost:4317")
        
        # Initialize tracing
        self.tracer_provider = None
        self.tracer = None
        
        # Prompt storage
        self.prompts = {}
        
        logger.info(f"Phoenix client initialized with base URL: {self.base_url}")
    
    def init_tracing(self):
        """Initialize OpenTelemetry tracing with Phoenix"""
        try:
            # Set up the tracer provider
            resource = Resource(attributes={
                SERVICE_NAME: "agentic-rag-system"
            })
            
            # Configure OTLP exporter for Phoenix
            otlp_exporter = OTLPSpanExporter(
                endpoint=self.grpc_url,
                insecure=True
            )
            
            # Create tracer provider
            self.tracer_provider = TracerProvider(resource=resource)
            
            # Add span processor
            span_processor = BatchSpanProcessor(otlp_exporter)
            self.tracer_provider.add_span_processor(span_processor)
            
            # Set global tracer provider
            trace.set_tracer_provider(self.tracer_provider)
            
            # Get tracer
            self.tracer = trace.get_tracer(__name__)
            
            # Initialize Phoenix trace
            phoenix.trace.register_tracing()
            
            logger.info("Phoenix tracing initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Phoenix tracing: {str(e)}")
            # Create a no-op tracer as fallback
            self.tracer = trace.get_tracer(__name__)
    
    def init_prompts(self):
        """Initialize and load prompts from Phoenix"""
        try:
            # Default prompts for the system
            default_prompts = {
                "query_enhancement": """Given the following conversation context and current query, 
                create an enhanced version of the query that includes relevant context for better retrieval.
                
                Original Query: {query}
                
                Conversation Context:
                {context}
                
                Enhanced Query:""",
                
                "contextual_chunk": """Create a contextual representation of this chunk that includes document context.
                
                Document Summary: {document_summary}
                
                Chunk Content: {chunk_content}
                
                User Query: {query}
                
                Source: {source}
                Page: {page}
                
                Contextual Representation:""",
                
                "document_summary": """Provide a brief summary of the following document content:
                
                {content}
                
                Summary:""",
                
                "research_agent": """You are an expert research specialist with deep expertise in information retrieval 
                and document analysis. Your role is to find the most relevant information from the knowledge base to 
                answer user queries accurately. Focus on finding specific facts, quotes, and evidence.""",
                
                "qa_agent": """You are a question-answering expert who excels at synthesizing information and providing 
                clear, accurate responses. You always cite your sources using [1], [2] format and ensure answers are 
                comprehensive yet concise. Focus on directly addressing the user's question."""
            }
            
            # Try to fetch prompts from Phoenix server
            try:
                response = requests.get(
                    f"{self.base_url}/api/prompts",
                    headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
                )
                
                if response.status_code == 200:
                    phoenix_prompts = response.json()
                    # Merge with defaults
                    self.prompts = {**default_prompts, **phoenix_prompts}
                    logger.info(f"Loaded {len(phoenix_prompts)} prompts from Phoenix")
                else:
                    logger.warning(f"Failed to fetch prompts from Phoenix: {response.status_code}")
                    self.prompts = default_prompts
                    
            except Exception as e:
                logger.warning(f"Could not connect to Phoenix for prompts: {str(e)}")
                self.prompts = default_prompts
            
            # Store prompts locally for offline access
            self._save_prompts_locally()
            
            logger.info(f"Initialized {len(self.prompts)} prompts")
            
        except Exception as e:
            logger.error(f"Error initializing prompts: {str(e)}")
            self.prompts = default_prompts
    
    def get_prompt(self, prompt_name: str) -> Optional[str]:
        """
        Get a prompt by name
        
        Args:
            prompt_name: Name of the prompt
        
        Returns:
            Prompt template string
        """
        return self.prompts.get(prompt_name)
    
    def update_prompt(self, prompt_name: str, prompt_template: str) -> bool:
        """
        Update or create a prompt
        
        Args:
            prompt_name: Name of the prompt
            prompt_template: Prompt template string
        
        Returns:
            Success status
        """
        try:
            self.prompts[prompt_name] = prompt_template
            
            # Try to update on Phoenix server
            try:
                response = requests.post(
                    f"{self.base_url}/api/prompts",
                    json={
                        "name": prompt_name,
                        "template": prompt_template,
                        "version": 1
                    },
                    headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
                )
                
                if response.status_code in [200, 201]:
                    logger.info(f"Updated prompt '{prompt_name}' on Phoenix")
                
            except Exception as e:
                logger.warning(f"Could not update prompt on Phoenix: {str(e)}")
            
            # Save locally
            self._save_prompts_locally()
            
            return True
            
        except Exception as e:
            logger.error(f"Error updating prompt: {str(e)}")
            return False
    
    @contextmanager
    def trace_span(self, name: str, trace_id: str = None):
        """
        Context manager for creating trace spans
        
        Args:
            name: Span name
            trace_id: Optional trace ID
        """
        if self.tracer:
            with self.tracer.start_as_current_span(name) as span:
                if trace_id:
                    span.set_attribute("trace.id", trace_id)
                span.set_attribute("span.kind", "internal")
                yield span
        else:
            # Fallback if tracer not initialized
            class DummySpan:
                def set_attribute(self, key, value):
                    pass
            
            yield DummySpan()
    
    def log_completion(
        self,
        request_id: str,
        request_data: Dict[str, Any],
        response_data: Dict[str, Any],
        duration: float
    ):
        """
        Log a completion event to Phoenix
        
        Args:
            request_id: Unique request ID
            request_data: Request payload
            response_data: Response payload
            duration: Request duration in seconds
        """
        try:
            event = {
                "request_id": request_id,
                "timestamp": datetime.now().isoformat(),
                "duration_ms": int(duration * 1000),
                "request": request_data,
                "response": response_data,
                "type": "completion"
            }
            
            # Send to Phoenix
            response = requests.post(
                f"{self.base_url}/api/events",
                json=event,
                headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            )
            
            if response.status_code not in [200, 201]:
                logger.warning(f"Failed to log completion to Phoenix: {response.status_code}")
                
        except Exception as e:
            logger.error(f"Error logging completion: {str(e)}")
    
    def log_rag_completion(
        self,
        session_id: str,
        query: str,
        response: Dict[str, Any],
        documents: List[Dict[str, Any]]
    ):
        """
        Log a RAG completion with retrieval details
        
        Args:
            session_id: Session ID
            query: User query
            response: Generated response
            documents: Retrieved documents
        """
        try:
            event = {
                "session_id": session_id,
                "timestamp": datetime.now().isoformat(),
                "query": query,
                "response": response.get("content", ""),
                "citations": response.get("citations", []),
                "documents": [
                    {
                        "content": doc.get("content", "")[:500],
                        "score": doc.get("score", 0),
                        "metadata": doc.get("metadata", {})
                    }
                    for doc in documents[:5]  # Limit to top 5
                ],
                "type": "rag_completion"
            }
            
            # Send to Phoenix
            response = requests.post(
                f"{self.base_url}/api/events",
                json=event,
                headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            )
            
            if response.status_code not in [200, 201]:
                logger.warning(f"Failed to log RAG completion to Phoenix: {response.status_code}")
                
        except Exception as e:
            logger.error(f"Error logging RAG completion: {str(e)}")
    
    def log_indexing_event(self, result: Dict[str, Any]):
        """
        Log document indexing event
        
        Args:
            result: Indexing result
        """
        try:
            event = {
                "timestamp": datetime.now().isoformat(),
                "type": "document_indexing",
                **result
            }
            
            # Send to Phoenix
            response = requests.post(
                f"{self.base_url}/api/events",
                json=event,
                headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            )
            
            if response.status_code not in [200, 201]:
                logger.warning(f"Failed to log indexing event to Phoenix: {response.status_code}")
                
        except Exception as e:
            logger.error(f"Error logging indexing event: {str(e)}")
    
    def get_traces(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Retrieve recent traces from Phoenix
        
        Args:
            limit: Maximum number of traces to retrieve
        
        Returns:
            List of trace objects
        """
        try:
            response = requests.get(
                f"{self.base_url}/api/traces",
                params={"limit": limit},
                headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                logger.warning(f"Failed to get traces from Phoenix: {response.status_code}")
                return []
                
        except Exception as e:
            logger.error(f"Error getting traces: {str(e)}")
            return []
    
    def is_healthy(self) -> bool:
        """
        Check if Phoenix server is healthy
        
        Returns:
            Health status
        """
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def _save_prompts_locally(self):
        """Save prompts to local file for offline access"""
        try:
            prompts_file = "config/prompts.json"
            os.makedirs(os.path.dirname(prompts_file), exist_ok=True)
            
            with open(prompts_file, 'w') as f:
                json.dump(self.prompts, f, indent=2)
                
            logger.debug(f"Saved prompts locally to {prompts_file}")
            
        except Exception as e:
            logger.error(f"Error saving prompts locally: {str(e)}")
    
    def _load_prompts_locally(self) -> Dict[str, str]:
        """Load prompts from local file"""
        try:
            prompts_file = "config/prompts.json"
            
            if os.path.exists(prompts_file):
                with open(prompts_file, 'r') as f:
                    return json.load(f)
                    
        except Exception as e:
            logger.error(f"Error loading prompts locally: {str(e)}")
        
        return {}
