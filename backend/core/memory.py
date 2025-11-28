"""
Conversation Memory Management
Handles conversation history storage and retrieval
"""
import os
import json
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import asyncpg
import redis.asyncio as redis
from loguru import logger

class ConversationMemory:
    """
    Manages conversation memory with PostgreSQL persistence
    and Redis caching for performance
    """
    
    def __init__(
        self,
        db_config: Dict[str, Any] = None,
        redis_config: Dict[str, Any] = None,
        max_messages: int = 50,
        ttl_seconds: int = 3600
    ):
        """
        Initialize Conversation Memory
        
        Args:
            db_config: PostgreSQL configuration
            redis_config: Redis configuration
            max_messages: Maximum messages to keep per session
            ttl_seconds: TTL for Redis cache
        """
        self.db_config = db_config or {
            "host": os.getenv("POSTGRES_HOST", "localhost"),
            "port": int(os.getenv("POSTGRES_PORT", 5432)),
            "user": os.getenv("POSTGRES_USER", "raguser"),
            "password": os.getenv("POSTGRES_PASSWORD", "ragpass"),
            "database": os.getenv("POSTGRES_DB", "ragdb")
        }
        
        self.redis_config = redis_config or {
            "host": os.getenv("REDIS_HOST", "localhost"),
            "port": int(os.getenv("REDIS_PORT", 6379)),
            "password": os.getenv("REDIS_PASSWORD", "")
        }
        
        self.max_messages = max_messages
        self.ttl_seconds = ttl_seconds
        
        # Connection pools
        self.db_pool = None
        self.redis_client = None
        
        logger.info(f"Conversation Memory initialized (max_messages={max_messages}, ttl={ttl_seconds}s)")
    
    async def init(self):
        """Initialize database and cache connections"""
        try:
            # Initialize PostgreSQL connection pool
            self.db_pool = await asyncpg.create_pool(
                host=self.db_config["host"],
                port=self.db_config["port"],
                user=self.db_config["user"],
                password=self.db_config["password"],
                database=self.db_config["database"],
                min_size=1,
                max_size=10,
                command_timeout=60,
                server_settings={'search_path': 'rag, public'}
            )

            # Initialize Redis client (redis>=5.0.0)
            redis_url = f"redis://{self.redis_config['host']}:{self.redis_config['port']}"
            self.redis_client = redis.Redis.from_url(
                redis_url,
                password=self.redis_config["password"] if self.redis_config["password"] else None,
                decode_responses=True,
                socket_connect_timeout=5
            )

            # Test Redis connection
            await self.redis_client.ping()

            logger.info("Memory storage connections initialized")

        except Exception as e:
            logger.error(f"Failed to initialize memory storage: {str(e)}")
            # Continue without Redis if it fails
            self.redis_client = None
    
    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Dict[str, Any] = None
    ) -> bool:
        """
        Add a message to conversation memory

        Args:
            session_id: Session identifier
            role: Message role (user/assistant/system)
            content: Message content
            metadata: Additional metadata

        Returns:
            Success status
        """
        try:
            if not self.db_pool:
                logger.error("Memory database pool not initialized")
                return False

            # Store in PostgreSQL
            async with self.db_pool.acquire() as conn:
                await conn.execute("""
                    INSERT INTO conversation_memory 
                    (session_id, role, content, metadata, timestamp)
                    VALUES ($1, $2, $3, $4, $5)
                """, session_id, role, content, json.dumps(metadata) if metadata else None,
                    datetime.now())
            
            # Update Redis cache
            if self.redis_client:
                cache_key = f"conversation:{session_id}"
                message = {
                    "role": role,
                    "content": content,
                    "metadata": metadata,
                    "timestamp": datetime.now().isoformat()
                }
                
                # Add to list and trim to max messages
                await self.redis_client.lpush(cache_key, json.dumps(message))
                await self.redis_client.ltrim(cache_key, 0, self.max_messages - 1)
                await self.redis_client.expire(cache_key, self.ttl_seconds)
            
            logger.debug(f"Added message to session {session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding message to memory: {str(e)}")
            return False
    
    async def get_conversation(
        self,
        session_id: str,
        limit: int = None
    ) -> List[Dict[str, Any]]:
        """
        Get conversation history for a session

        Args:
            session_id: Session identifier
            limit: Maximum messages to retrieve

        Returns:
            List of messages
        """
        try:
            if not self.db_pool:
                logger.error("Memory database pool not initialized")
                return []

            limit = limit or self.max_messages

            # Try Redis cache first
            if self.redis_client:
                cache_key = f"conversation:{session_id}"
                cached = await self.redis_client.lrange(cache_key, 0, limit - 1)
                
                if cached:
                    messages = []
                    for msg_json in cached:
                        try:
                            messages.append(json.loads(msg_json))
                        except json.JSONDecodeError:
                            continue
                    
                    if messages:
                        logger.debug(f"Retrieved {len(messages)} messages from cache for session {session_id}")
                        return messages[::-1]  # Reverse to get chronological order
            
            # Fallback to PostgreSQL
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT role, content, metadata, timestamp
                    FROM conversation_memory
                    WHERE session_id = $1
                    ORDER BY timestamp DESC
                    LIMIT $2
                """, session_id, limit)
                
                messages = []
                for row in rows:
                    messages.append({
                        "role": row["role"],
                        "content": row["content"],
                        "metadata": json.loads(row["metadata"]) if row["metadata"] else None,
                        "timestamp": row["timestamp"].isoformat()
                    })
                
                # Update cache
                if self.redis_client and messages:
                    cache_key = f"conversation:{session_id}"
                    for msg in messages:
                        await self.redis_client.lpush(cache_key, json.dumps(msg))
                    await self.redis_client.ltrim(cache_key, 0, self.max_messages - 1)
                    await self.redis_client.expire(cache_key, self.ttl_seconds)
                
                logger.debug(f"Retrieved {len(messages)} messages from database for session {session_id}")
                return messages[::-1]  # Reverse to get chronological order
                
        except Exception as e:
            logger.error(f"Error retrieving conversation: {str(e)}")
            return []
    
    async def clear_session(self, session_id: str) -> bool:
        """
        Clear all messages for a session

        Args:
            session_id: Session identifier

        Returns:
            Success status
        """
        try:
            if not self.db_pool:
                logger.error("Memory database pool not initialized")
                return False

            # Clear from PostgreSQL
            async with self.db_pool.acquire() as conn:
                await conn.execute("""
                    DELETE FROM conversation_memory
                    WHERE session_id = $1
                """, session_id)
            
            # Clear from Redis
            if self.redis_client:
                cache_key = f"conversation:{session_id}"
                await self.redis_client.delete(cache_key)
            
            logger.info(f"Cleared conversation for session {session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing session: {str(e)}")
            return False
    
    async def get_session_summary(
        self,
        session_id: str
    ) -> Dict[str, Any]:
        """
        Get summary statistics for a session

        Args:
            session_id: Session identifier

        Returns:
            Session summary
        """
        try:
            if not self.db_pool:
                logger.error("Memory database pool not initialized")
                return {
                    "session_id": session_id,
                    "error": "Database pool not initialized"
                }

            async with self.db_pool.acquire() as conn:
                # Get message count by role
                role_counts = await conn.fetch("""
                    SELECT role, COUNT(*) as count
                    FROM conversation_memory
                    WHERE session_id = $1
                    GROUP BY role
                """, session_id)
                
                # Get time range
                time_range = await conn.fetchrow("""
                    SELECT MIN(timestamp) as start_time, 
                           MAX(timestamp) as end_time,
                           COUNT(*) as total_messages
                    FROM conversation_memory
                    WHERE session_id = $1
                """, session_id)
                
                summary = {
                    "session_id": session_id,
                    "total_messages": time_range["total_messages"] if time_range else 0,
                    "start_time": time_range["start_time"].isoformat() if time_range and time_range["start_time"] else None,
                    "end_time": time_range["end_time"].isoformat() if time_range and time_range["end_time"] else None,
                    "message_counts": {
                        row["role"]: row["count"]
                        for row in role_counts
                    }
                }
                
                return summary
                
        except Exception as e:
            logger.error(f"Error getting session summary: {str(e)}")
            return {
                "session_id": session_id,
                "error": str(e)
            }
    
    async def get_active_sessions(
        self,
        since_hours: int = 24
    ) -> List[str]:
        """
        Get list of active sessions in the last N hours

        Args:
            since_hours: Hours to look back

        Returns:
            List of session IDs
        """
        try:
            if not self.db_pool:
                logger.error("Memory database pool not initialized")
                return []

            since = datetime.now() - timedelta(hours=since_hours)

            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT DISTINCT session_id
                    FROM conversation_memory
                    WHERE timestamp > $1
                    ORDER BY session_id
                """, since)
                
                return [row["session_id"] for row in rows]
                
        except Exception as e:
            logger.error(f"Error getting active sessions: {str(e)}")
            return []
    
    async def cleanup_old_sessions(
        self,
        older_than_days: int = 7
    ) -> int:
        """
        Clean up old conversation sessions

        Args:
            older_than_days: Delete sessions older than N days

        Returns:
            Number of messages deleted
        """
        try:
            if not self.db_pool:
                logger.error("Memory database pool not initialized")
                return 0

            cutoff = datetime.now() - timedelta(days=older_than_days)

            async with self.db_pool.acquire() as conn:
                result = await conn.execute("""
                    DELETE FROM conversation_memory
                    WHERE timestamp < $1
                """, cutoff)
                
                deleted = int(result.split()[-1])
                logger.info(f"Cleaned up {deleted} old conversation messages")
                
                return deleted
                
        except Exception as e:
            logger.error(f"Error cleaning up old sessions: {str(e)}")
            return 0
    
    async def close(self):
        """Close database and cache connections"""
        try:
            if self.db_pool:
                await self.db_pool.close()
                logger.info("Memory database pool closed")

            if self.redis_client:
                await self.redis_client.close()
                logger.info("Redis client closed")

            logger.info("Memory storage connections closed")

        except Exception as e:
            logger.error(f"Error closing memory storage: {str(e)}")
