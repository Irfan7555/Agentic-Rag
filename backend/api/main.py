"""
Main FastAPI application for Agentic RAG System
"""
import os
import time
import json
import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from loguru import logger

from backend.api.routes import chat, index, health, traces
from backend.core.rag_engine import RAGEngine
from backend.core.memory import ConversationMemory
from backend.utils.phoenix_client import PhoenixClient
from backend.utils.database import Database
from backend.utils.ollama_client import OllamaClient

# Configure logging
logger.add("logs/api.log", rotation="10 MB", retention="7 days", level="INFO")

# Initialize components
phoenix_client = PhoenixClient()
database = Database()
memory = ConversationMemory()
ollama_client = OllamaClient()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("Starting Agentic RAG System...")

    # Initialize database connection
    await database.init()

    # Initialize conversation memory
    await memory.init()

    # Initialize Phoenix tracing
    phoenix_client.init_tracing()

    # Initialize prompts from Phoenix
    phoenix_client.init_prompts()

    # Test Ollama connection
    if not await ollama_client.test_connection():
        logger.warning("Ollama not available - please ensure it's running on port 11434")

    logger.info("System initialized successfully")

    yield

    # Shutdown
    logger.info("Shutting down Agentic RAG System...")
    await memory.close()
    await database.close()
    logger.info("System shutdown complete")

# Create FastAPI app
app = FastAPI(
    title="Agentic RAG System API",
    description="OpenSource Agentic RAG with OpenWebUI integration",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response Models
class Message(BaseModel):
    role: str = Field(..., description="Message role: system, user, or assistant")
    content: str = Field(..., description="Message content")

class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request"""
    model: str = Field(default="llama3.2:latest", description="Model name")
    messages: List[Message] = Field(..., description="Conversation messages")
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=2048, ge=1)
    stream: bool = Field(default=False)
    top_p: float = Field(default=0.95, ge=0, le=1)
    frequency_penalty: float = Field(default=0, ge=-2, le=2)
    presence_penalty: float = Field(default=0, ge=-2, le=2)
    stop: Optional[List[str]] = Field(default=None)
    user: Optional[str] = Field(default=None)

class Citation(BaseModel):
    """Citation metadata"""
    id: str
    source: str
    page: Optional[int] = None
    text: str
    score: float = Field(ge=0, le=1)

class ChatMessage(BaseModel):
    """Chat message with citations"""
    role: str
    content: str
    citations: Optional[List[Citation]] = None

class ChatChoice(BaseModel):
    """Chat completion choice"""
    index: int
    message: ChatMessage
    finish_reason: str

class Usage(BaseModel):
    """Token usage statistics"""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response"""
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatChoice]
    usage: Usage

# Initialize RAG Engine (lazy agent initialization)
rag_engine = None

async def get_rag_engine():
    """Get or initialize RAG engine"""
    global rag_engine
    if rag_engine is None:
        rag_engine = RAGEngine(
            database=database,
            phoenix_client=phoenix_client,
            ollama_client=ollama_client,
            memory=memory,
            skip_agents=False  # Agents needed for queries
        )
    return rag_engine

@app.post("/chat/completions", response_model=ChatCompletionResponse)
@app.post("/api/chat/completions", response_model=ChatCompletionResponse)
@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    background_tasks: BackgroundTasks
):
    """
    OpenWebUI-compatible chat completion endpoint
    Supports /chat/completions, /api/chat/completions, and /v1/chat/completions
    """
    start_time = time.time()
    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    
    try:
        # Start Phoenix trace
        with phoenix_client.trace_span("chat_completion", request_id) as span:
            span.set_attribute("model", request.model)
            span.set_attribute("user", request.user or "anonymous")
            
            # Extract conversation history
            messages = [{"role": m.role, "content": m.content} for m in request.messages]
            
            # Get user query (last user message)
            user_query = next((m["content"] for m in reversed(messages) if m["role"] == "user"), None)
            if not user_query:
                raise HTTPException(status_code=400, detail="No user message found")
            
            # Add to conversation memory
            session_id = request.user or request_id
            for msg in messages[:-1]:  # Add history except last message
                await memory.add_message(session_id, msg["role"], msg["content"])
            
            # Get RAG engine
            engine = await get_rag_engine()

            # Process with RAG engine
            response = await engine.process_query(
                query=user_query,
                session_id=session_id,
                model=request.model,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=request.stream
            )
            
            # Add response to memory
            await memory.add_message(session_id, "assistant", response["content"])
            
            # Calculate token usage (approximate)
            prompt_tokens = sum(len(m["content"].split()) * 1.3 for m in messages)
            completion_tokens = len(response["content"].split()) * 1.3
            
            # Format response
            chat_response = ChatCompletionResponse(
                id=request_id,
                created=int(time.time()),
                model=request.model,
                choices=[
                    ChatChoice(
                        index=0,
                        message=ChatMessage(
                            role="assistant",
                            content=response["content"],
                            citations=response.get("citations")
                        ),
                        finish_reason="stop"
                    )
                ],
                usage=Usage(
                    prompt_tokens=int(prompt_tokens),
                    completion_tokens=int(completion_tokens),
                    total_tokens=int(prompt_tokens + completion_tokens)
                )
            )
            
            # Log metrics
            duration = time.time() - start_time
            span.set_attribute("duration_ms", int(duration * 1000))
            span.set_attribute("tokens_used", chat_response.usage.total_tokens)
            
            # Background task to update analytics
            background_tasks.add_task(
                phoenix_client.log_completion,
                request_id,
                request.dict(),
                chat_response.dict(),
                duration
            )
            
            logger.info(f"Chat completion {request_id} processed in {duration:.2f}s")
            
            return chat_response
            
    except Exception as e:
        logger.error(f"Error in chat completion: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/index")
async def index_documents(
    file_path: str,
    background_tasks: BackgroundTasks
):
    """
    Index documents endpoint
    """
    try:
        from backend.indexer.main import DocumentIndexer
        
        indexer = DocumentIndexer(database=database, phoenix_client=phoenix_client)
        
        # Run indexing in background
        background_tasks.add_task(indexer.index_document, file_path)
        
        return JSONResponse(
            status_code=202,
            content={
                "status": "accepted",
                "message": f"Document {file_path} queued for indexing"
            }
        )
    except Exception as e:
        logger.error(f"Error queuing document for indexing: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    health_status = {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "components": {
            "database": "unknown",
            "ollama": "unknown",
            "phoenix": "unknown"
        }
    }
    
    # Check database
    try:
        await database.health_check()
        health_status["components"]["database"] = "healthy"
    except:
        health_status["components"]["database"] = "unhealthy"
        health_status["status"] = "degraded"
    
    # Check Ollama
    try:
        if await ollama_client.test_connection():
            health_status["components"]["ollama"] = "healthy"
        else:
            health_status["components"]["ollama"] = "unhealthy"
            health_status["status"] = "degraded"
    except:
        health_status["components"]["ollama"] = "unhealthy"
        health_status["status"] = "degraded"
    
    # Check Phoenix
    try:
        if phoenix_client.is_healthy():
            health_status["components"]["phoenix"] = "healthy"
        else:
            health_status["components"]["phoenix"] = "unhealthy"
            health_status["status"] = "degraded"
    except:
        health_status["components"]["phoenix"] = "unhealthy"
        health_status["status"] = "degraded"
    
    status_code = 200 if health_status["status"] == "healthy" else 503
    return JSONResponse(status_code=status_code, content=health_status)

@app.get("/traces")
async def get_traces(limit: int = 100):
    """
    Get Phoenix traces
    """
    try:
        traces = phoenix_client.get_traces(limit=limit)
        return JSONResponse(content={"traces": traces})
    except Exception as e:
        logger.error(f"Error fetching traces: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/v1/models")
@app.get("/models")
async def list_models():
    """
    List available models - OpenAI-compatible endpoint for OpenWebUI
    Returns list of models that can be used with this backend
    Supports both /models and /v1/models paths
    """
    return {
        "object": "list",
        "data": [
            {
                "id": "llama3.2:latest",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "ollama",
                "permission": [],
                "root": "llama3.2:latest",
                "parent": None
            }
        ]
    }

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "Agentic RAG System API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "models": "/v1/models",
            "chat": "/chat/completions",
            "index": "/index",
            "health": "/health",
            "traces": "/traces",
            "docs": "/docs"
        }
    }

# Include routers
app.include_router(chat.router, prefix="/api/chat", tags=["chat"])
app.include_router(index.router, prefix="/api/index", tags=["index"])
app.include_router(health.router, prefix="/api/health", tags=["health"])
app.include_router(traces.router, prefix="/api/traces", tags=["traces"])

@app.post("/test-ollama")
async def test_ollama(query: str):
    """
    Test Ollama connection with a simple query
    """
    try:
        response = await ollama_client.chat_completion(
            messages=[{"role": "user", "content": query}],
            model="llama3.2:latest"
        )
        return response
    except Exception as e:
        logger.error(f"Error in test-ollama: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
