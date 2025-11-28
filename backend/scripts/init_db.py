"""
Database initialization script
Sets up PostgreSQL with PGVector extension and required tables
"""
import os
import sys
import asyncio
from pathlib import Path
from loguru import logger
import asyncpg
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

async def init_database():
    """Initialize PostgreSQL database with PGVector"""
    
    # Database configuration
    db_config = {
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": int(os.getenv("POSTGRES_PORT", 5432)),
        "user": os.getenv("POSTGRES_USER", "raguser"),
        "password": os.getenv("POSTGRES_PASSWORD", "ragpass"),
        "database": os.getenv("POSTGRES_DB", "ragdb")
    }
    
    logger.info(f"Connecting to PostgreSQL at {db_config['host']}:{db_config['port']}")
    
    try:
        # Create connection
        conn = await asyncpg.connect(
            host=db_config["host"],
            port=db_config["port"],
            user=db_config["user"],
            password=db_config["password"],
            database=db_config["database"]
        )
        
        # Enable PGVector extension
        logger.info("Enabling PGVector extension...")
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        await conn.execute("CREATE EXTENSION IF NOT EXISTS \"uuid-ossp\";")

        # Create RAG schema (required by PGVectorStore)
        logger.info("Creating RAG schema...")
        await conn.execute("CREATE SCHEMA IF NOT EXISTS rag;")

        # Create embeddings table for LlamaIndex
        logger.info("Creating embeddings table...")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                id SERIAL PRIMARY KEY,
                document_id VARCHAR(255),
                chunk_id INTEGER,
                content TEXT,
                metadata JSONB,
                embedding vector(384),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Create index for vector similarity search
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS embeddings_embedding_idx 
            ON embeddings 
            USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 100);
        """)
        
        # Create conversation memory table
        logger.info("Creating conversation memory table...")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS conversation_memory (
                id SERIAL PRIMARY KEY,
                session_id VARCHAR(255) NOT NULL,
                role VARCHAR(50) NOT NULL,
                content TEXT NOT NULL,
                metadata JSONB,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Create index for session queries
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS conversation_memory_session_idx 
            ON conversation_memory (session_id, timestamp DESC);
        """)
        
        # Create documents metadata table
        logger.info("Creating documents metadata table...")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id SERIAL PRIMARY KEY,
                file_path VARCHAR(500) UNIQUE,
                file_name VARCHAR(255),
                file_type VARCHAR(50),
                file_size BIGINT,
                content_hash VARCHAR(64),
                metadata JSONB,
                indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Create citations table
        logger.info("Creating citations table...")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS citations (
                id SERIAL PRIMARY KEY,
                query_id VARCHAR(255),
                document_id INTEGER REFERENCES documents(id),
                chunk_id INTEGER,
                citation_text TEXT,
                relevance_score FLOAT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Create evaluation results table
        logger.info("Creating evaluation results table...")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS evaluation_results (
                id SERIAL PRIMARY KEY,
                evaluation_id VARCHAR(255) UNIQUE,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metrics JSONB,
                detailed_results JSONB,
                aggregated_scores JSONB,
                metadata JSONB
            );
        """)
        
        # Create Phoenix prompts table
        logger.info("Creating Phoenix prompts table...")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS phoenix_prompts (
                id SERIAL PRIMARY KEY,
                prompt_name VARCHAR(255) UNIQUE,
                prompt_template TEXT,
                version INTEGER DEFAULT 1,
                metadata JSONB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Create agent execution logs table
        logger.info("Creating agent execution logs table...")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS agent_logs (
                id SERIAL PRIMARY KEY,
                execution_id VARCHAR(255),
                agent_name VARCHAR(100),
                task_description TEXT,
                input_data JSONB,
                output_data JSONB,
                duration_ms INTEGER,
                status VARCHAR(50),
                error_message TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Create API request logs table
        logger.info("Creating API request logs table...")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS api_logs (
                id SERIAL PRIMARY KEY,
                request_id VARCHAR(255) UNIQUE,
                endpoint VARCHAR(255),
                method VARCHAR(10),
                request_body JSONB,
                response_body JSONB,
                status_code INTEGER,
                duration_ms INTEGER,
                user_id VARCHAR(255),
                ip_address VARCHAR(45),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Close connection
        await conn.close()
        
        logger.info("Database initialization completed successfully!")
        
        # Also create SQLAlchemy engine for sync operations
        engine = create_engine(
            f"postgresql://{db_config['user']}:{db_config['password']}@"
            f"{db_config['host']}:{db_config['port']}/{db_config['database']}"
        )
        
        # Test connection
        with engine.connect() as conn_sync:
            result = conn_sync.execute(text("SELECT version()"))
            version = result.scalar()
            logger.info(f"PostgreSQL version: {version}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize database: {str(e)}")
        return False

async def main():
    """Main entry point"""
    logger.info("Starting database initialization...")
    
    # Wait for PostgreSQL to be ready
    max_retries = 30
    retry_delay = 2
    
    for attempt in range(max_retries):
        try:
            success = await init_database()
            if success:
                logger.info("Database initialization successful!")
                sys.exit(0)
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1}/{max_retries} failed: {str(e)}")
            if attempt < max_retries - 1:
                logger.info(f"Retrying in {retry_delay} seconds...")
                await asyncio.sleep(retry_delay)
            else:
                logger.error("Maximum retries exceeded. Database initialization failed.")
                sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
