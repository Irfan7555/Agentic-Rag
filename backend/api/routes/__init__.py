"""
API Routes Package
"""
from .chat import router as chat_router
from .index import router as index_router
from .health import router as health_router
from .traces import router as traces_router

__all__ = [
    "chat_router",
    "index_router",
    "health_router",
    "traces_router"
]
