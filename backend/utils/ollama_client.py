"""
Ollama Client for Llama 3.2 and Nomic Embed Text
Compatible with OpenAI API format where possible
"""
import os
import json
import httpx
from typing import Dict, Any, Optional, List, AsyncGenerator
from loguru import logger

class OllamaClient:
    """
    Client for interacting with Ollama server
    """
    
    def __init__(self, base_url: str = None):
        """
        Initialize Ollama client
        
        Args:
            base_url: Base URL for Ollama server (default: from env or http://localhost:11434)
        """
        self.base_url = base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")
        
        # Endpoints
        self.v1_base_url = f"{self.base_url}/v1"
        self.completions_url = f"{self.v1_base_url}/chat/completions"
        self.embeddings_url = f"{self.base_url}/api/embeddings" # Using native API for embeddings as it's often more reliable
        self.models_url = f"{self.base_url}/api/tags"

        # HTTP client
        self.client = httpx.AsyncClient(timeout=120.0)
        
        # Default model configuration
        self.default_model = "llama3.2:latest"
        self.embedding_model = "nomic-embed-text"
        
        logger.info(f"Ollama client initialized with base URL: {self.base_url}")
    
    async def test_connection(self) -> bool:
        """
        Test connection to Ollama server
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            response = await self.client.get(self.models_url)
            if response.status_code == 200:
                data = response.json()
                models = data.get("models", [])
                logger.info(f"Ollama connected. Available models: {len(models)}")
                return True
            else:
                logger.warning(f"Ollama connection test failed: {response.status_code}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {str(e)}")
            return False
    
    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str = None,
        temperature: float = 0.7,
        max_tokens: int = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        OpenAI-compatible chat completion
        
        Args:
            messages: List of message dictionaries
            model: Model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            **kwargs: Additional parameters
        
        Returns:
            OpenAI-compatible response
        """
        try:
            payload = {
                "model": model or self.default_model,
                "messages": messages,
                "temperature": temperature,
                **kwargs
            }
            
            if max_tokens:
                payload["max_tokens"] = max_tokens
            
            response = await self.client.post(
                self.completions_url,
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                logger.error(f"Chat completion failed: {response.status_code} - {response.text}")
                return {
                    "error": {
                        "message": f"Ollama error: {response.status_code}",
                        "type": "api_error",
                        "code": response.status_code
                    }
                }
                
        except Exception as e:
            logger.error(f"Error in chat completion: {str(e)}")
            return {
                "error": {
                    "message": str(e),
                    "type": "connection_error"
                }
            }

    async def get_embeddings(
        self,
        text: str,
        model: str = None
    ) -> List[float]:
        """
        Get text embeddings using Ollama
        
        Args:
            text: Text to embed
            model: Embedding model (default: nomic-embed-text)
        
        Returns:
            Embedding vector
        """
        try:
            payload = {
                "model": model or self.embedding_model,
                "prompt": text
            }
            
            response = await self.client.post(
                self.embeddings_url,
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                data = response.json()
                return data.get("embedding", [])
            else:
                logger.error(f"Embedding generation failed: {response.status_code} - {response.text}")
                return []
                
        except Exception as e:
            logger.error(f"Error getting embeddings: {str(e)}")
            return []
    
    async def close(self):
        """Close HTTP client"""
        await self.client.aclose()
    
    def __del__(self):
        """Cleanup on deletion"""
        try:
            # We can't await in __del__, but we can try to schedule it if there's a loop
            # Or just let the OS handle socket cleanup
            pass
        except:
            pass
