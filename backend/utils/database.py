"""
Database Utility Module
Handles PostgreSQL connections and operations
"""
import os
from typing import Dict, Any, Optional, List
import asyncpg
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from loguru import logger

class Database:
    """
    Database utility class for PostgreSQL operations
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize Database utility
        
        Args:
            config: Database configuration
        """
        self.config = config or {
            "host": os.getenv("POSTGRES_HOST", "localhost"),
            "port": int(os.getenv("POSTGRES_PORT", 5432)),
            "user": os.getenv("POSTGRES_USER", "raguser"),
            "password": os.getenv("POSTGRES_PASSWORD", "ragpass"),
            "database": os.getenv("POSTGRES_DB", "ragdb")
        }
        
        self.pool = None
        self.engine = None
        
        logger.info(f"Database utility initialized for {self.config['host']}:{self.config['port']}")
    
    async def init(self):
        """Initialize database connection pool"""
        try:
            # Create async connection pool
            self.pool = await asyncpg.create_pool(
                host=self.config["host"],
                port=self.config["port"],
                user=self.config["user"],
                password=self.config["password"],
                database=self.config["database"],
                min_size=2,
                max_size=20,
                command_timeout=60,
                server_settings={'search_path': 'rag, public'}
            )
            
            # Create SQLAlchemy engine for sync operations
            self.engine = create_engine(
                self.get_connection_string(),
                pool_size=10,
                max_overflow=20,
                pool_pre_ping=True
            )
            
            logger.info("Database connection pool initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize database pool: {str(e)}")
            raise
    
    def get_connection_string(self) -> str:
        """
        Get PostgreSQL connection string
        
        Returns:
            Connection string
        """
        return (
            f"postgresql://{self.config['user']}:{self.config['password']}@"
            f"{self.config['host']}:{self.config['port']}/{self.config['database']}"
        )
    
    async def execute(self, query: str, *args) -> str:
        """
        Execute a query without returning results

        Args:
            query: SQL query
            *args: Query parameters

        Returns:
            Execution status
        """
        if not self.pool:
            raise RuntimeError("Database pool not initialized. Call init() first.")
        async with self.pool.acquire() as conn:
            return await conn.execute(query, *args)
    
    async def fetch_one(self, query: str, *args) -> Optional[asyncpg.Record]:
        """
        Fetch a single row

        Args:
            query: SQL query
            *args: Query parameters

        Returns:
            Single row or None
        """
        if not self.pool:
            raise RuntimeError("Database pool not initialized. Call init() first.")
        async with self.pool.acquire() as conn:
            return await conn.fetchrow(query, *args)
    
    async def fetch_all(self, query: str, *args) -> List[asyncpg.Record]:
        """
        Fetch all rows

        Args:
            query: SQL query
            *args: Query parameters

        Returns:
            List of rows
        """
        if not self.pool:
            raise RuntimeError("Database pool not initialized. Call init() first.")
        async with self.pool.acquire() as conn:
            return await conn.fetch(query, *args)
    
    async def health_check(self) -> bool:
        """
        Check database health

        Returns:
            Health status
        """
        try:
            if not self.pool:
                logger.error("Database pool not initialized")
                return False
            async with self.pool.acquire() as conn:
                result = await conn.fetchval("SELECT 1")
                return result == 1
        except Exception as e:
            logger.error(f"Database health check failed: {str(e)}")
            return False
    
    async def close(self):
        """Close database connections"""
        if self.pool:
            await self.pool.close()
            logger.info("Database connection pool closed")
        
        if self.engine:
            self.engine.dispose()
            logger.info("SQLAlchemy engine disposed")
    
    def get_session(self):
        """
        Get SQLAlchemy session
        
        Returns:
            Database session
        """
        if not self.engine:
            raise RuntimeError("Database engine not initialized")
        
        Session = sessionmaker(bind=self.engine)
        return Session()
