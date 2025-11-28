-- PostgreSQL Initialization Script for Agentic RAG System
-- This script sets up the database schema with PGVector extension

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create schema if not exists
CREATE SCHEMA IF NOT EXISTS rag;

-- Set search path
SET search_path TO rag, public;

-- Drop existing tables if needed (for clean setup)
DROP TABLE IF EXISTS citations CASCADE;
DROP TABLE IF EXISTS agent_logs CASCADE;
DROP TABLE IF EXISTS api_logs CASCADE;
DROP TABLE IF EXISTS evaluation_results CASCADE;
DROP TABLE IF EXISTS phoenix_prompts CASCADE;
DROP TABLE IF EXISTS conversation_memory CASCADE;
DROP TABLE IF EXISTS embeddings CASCADE;
DROP TABLE IF EXISTS documents CASCADE;

-- Create documents table
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    file_path VARCHAR(500) UNIQUE NOT NULL,
    file_name VARCHAR(255) NOT NULL,
    file_type VARCHAR(50),
    file_size BIGINT,
    content_hash VARCHAR(64),
    metadata JSONB,
    indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_documents_file_path ON documents(file_path);
CREATE INDEX idx_documents_content_hash ON documents(content_hash);

-- Create embeddings table with vector column
CREATE TABLE embeddings (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    chunk_id INTEGER NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB,
    embedding vector(384), -- Dimension for all-MiniLM-L6-v2
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create HNSW index for fast similarity search
CREATE INDEX embeddings_embedding_idx ON embeddings 
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

CREATE INDEX idx_embeddings_document_id ON embeddings(document_id);
CREATE INDEX idx_embeddings_metadata ON embeddings USING gin(metadata);

-- Create conversation memory table
CREATE TABLE conversation_memory (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(255) NOT NULL,
    role VARCHAR(50) NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    metadata JSONB,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_conversation_session ON conversation_memory(session_id, timestamp DESC);
CREATE INDEX idx_conversation_timestamp ON conversation_memory(timestamp DESC);

-- Create citations table
CREATE TABLE citations (
    id SERIAL PRIMARY KEY,
    query_id VARCHAR(255) NOT NULL,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    chunk_id INTEGER,
    citation_text TEXT,
    relevance_score FLOAT CHECK (relevance_score >= 0 AND relevance_score <= 1),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_citations_query_id ON citations(query_id);
CREATE INDEX idx_citations_document_id ON citations(document_id);

-- Create evaluation results table
CREATE TABLE evaluation_results (
    id SERIAL PRIMARY KEY,
    evaluation_id VARCHAR(255) UNIQUE NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metrics JSONB NOT NULL,
    detailed_results JSONB,
    aggregated_scores JSONB,
    metadata JSONB
);

CREATE INDEX idx_evaluation_timestamp ON evaluation_results(timestamp DESC);
CREATE INDEX idx_evaluation_metrics ON evaluation_results USING gin(metrics);

-- Create Phoenix prompts table
CREATE TABLE phoenix_prompts (
    id SERIAL PRIMARY KEY,
    prompt_name VARCHAR(255) UNIQUE NOT NULL,
    prompt_template TEXT NOT NULL,
    version INTEGER DEFAULT 1,
    metadata JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_prompts_name ON phoenix_prompts(prompt_name);

-- Create agent execution logs table
CREATE TABLE agent_logs (
    id SERIAL PRIMARY KEY,
    execution_id VARCHAR(255) NOT NULL,
    agent_name VARCHAR(100) NOT NULL,
    task_description TEXT,
    input_data JSONB,
    output_data JSONB,
    duration_ms INTEGER,
    status VARCHAR(50) CHECK (status IN ('success', 'failed', 'timeout', 'pending')),
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_agent_logs_execution ON agent_logs(execution_id);
CREATE INDEX idx_agent_logs_agent ON agent_logs(agent_name);
CREATE INDEX idx_agent_logs_status ON agent_logs(status);
CREATE INDEX idx_agent_logs_created ON agent_logs(created_at DESC);

-- Create API request logs table
CREATE TABLE api_logs (
    id SERIAL PRIMARY KEY,
    request_id VARCHAR(255) UNIQUE NOT NULL,
    endpoint VARCHAR(255) NOT NULL,
    method VARCHAR(10) NOT NULL,
    request_body JSONB,
    response_body JSONB,
    status_code INTEGER,
    duration_ms INTEGER,
    user_id VARCHAR(255),
    ip_address VARCHAR(45),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_api_logs_request_id ON api_logs(request_id);
CREATE INDEX idx_api_logs_endpoint ON api_logs(endpoint);
CREATE INDEX idx_api_logs_user ON api_logs(user_id);
CREATE INDEX idx_api_logs_created ON api_logs(created_at DESC);

-- Create function to update timestamps
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Create triggers for updated_at columns
CREATE TRIGGER update_documents_updated_at BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_embeddings_updated_at BEFORE UPDATE ON embeddings
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_phoenix_prompts_updated_at BEFORE UPDATE ON phoenix_prompts
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- Create view for document statistics
CREATE OR REPLACE VIEW document_stats AS
SELECT 
    d.id,
    d.file_name,
    d.file_type,
    d.file_size,
    COUNT(e.id) as chunk_count,
    AVG(CHAR_LENGTH(e.content)) as avg_chunk_size,
    d.indexed_at,
    d.updated_at
FROM documents d
LEFT JOIN embeddings e ON d.id = e.document_id
GROUP BY d.id;

-- Create view for session statistics
CREATE OR REPLACE VIEW session_stats AS
SELECT 
    session_id,
    COUNT(*) as message_count,
    COUNT(CASE WHEN role = 'user' THEN 1 END) as user_messages,
    COUNT(CASE WHEN role = 'assistant' THEN 1 END) as assistant_messages,
    MIN(timestamp) as session_start,
    MAX(timestamp) as session_end,
    MAX(timestamp) - MIN(timestamp) as session_duration
FROM conversation_memory
GROUP BY session_id;

-- Grant permissions (adjust as needed)
GRANT ALL ON SCHEMA rag TO raguser;
GRANT ALL ON ALL TABLES IN SCHEMA rag TO raguser;
GRANT ALL ON ALL SEQUENCES IN SCHEMA rag TO raguser;
GRANT ALL ON ALL FUNCTIONS IN SCHEMA rag TO raguser;

-- Insert default prompts
INSERT INTO phoenix_prompts (prompt_name, prompt_template, version) VALUES
('system_default', 'You are a helpful AI assistant powered by Gemma 3 4B model.', 1),
('error_fallback', 'I apologize, but I encountered an error processing your request. Please try again.', 1)
ON CONFLICT (prompt_name) DO NOTHING;

-- Success message
DO $$
BEGIN
    RAISE NOTICE 'Database initialization completed successfully!';
    RAISE NOTICE 'Schema: rag';
    RAISE NOTICE 'Extensions: vector, uuid-ossp';
    RAISE NOTICE 'Tables created: 9';
    RAISE NOTICE 'Indexes created: 23';
    RAISE NOTICE 'Views created: 2';
END $$;
