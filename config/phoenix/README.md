# Arize Phoenix Configuration

This directory contains configuration files for Arize Phoenix observability.

## Files

### phoenix.yml
Main Phoenix configuration including:
- Server settings (host, ports)
- Tracing configuration (OTLP endpoints)
- Storage settings (local vs cloud)
- Prompt management settings
- Logging configuration
- Feature flags
- Model provider configuration
- Retention policies

## Phoenix Integration

Phoenix provides observability for the RAG system through:

### 1. Prompt Management
- **Initialization**: `backend/scripts/init_prompts.py`
- **Storage**: Local backup in `config/prompts.json`
- **Retrieval**: `backend/utils/phoenix_client.py:get_prompt()`

**11 Prompts Initialized**:
1. query_enhancement
2. contextual_chunk
3. document_summary
4. research_agent
5. qa_agent
6. answer_template
7. evaluation_prompt
8. reranking_prompt
9. citation_extraction
10. conversation_summary
11. contextual_summary

### 2. Tracing with OpenTelemetry
- **Exporter**: OTLP gRPC to phoenix:4317
- **Service**: "agentic-rag-system"
- **Spans**:
  - chat_completion
  - rag_pipeline
  - document_indexing
  - agent_processing
  - query_enhancement
  - contextual_chunking
  - vector_search
  - reranking

### 3. Event Logging
- Completion events (LLM calls)
- RAG completion events (retrieval + generation)
- Document indexing events
- Agent execution tracking

## Access Phoenix UI

```bash
# Open Phoenix dashboard
open http://localhost:6006

# Features:
# - View traces for all RAG operations
# - Monitor LLM call performance
# - Debug retrieval quality
# - Analyze agent behavior
# - View prompt versions
```

## Troubleshooting

### Phoenix "Unhealthy" in Health Check
**This is expected!** Phoenix OSS doesn't have the Cloud API endpoints that the backend tries to use. However:
- ✅ OTLP tracing still works
- ✅ Traces appear in UI
- ✅ Prompts are saved locally as backup

### Verify Phoenix is Running
```bash
docker ps | grep phoenix
# Should show "Up" status

curl http://localhost:6006
# Should return Phoenix UI
```

### Check Traces
1. Open http://localhost:6006
2. Navigate to "Traces" tab
3. Send a query through the RAG system
4. Verify trace appears with spans

## Data Storage

Phoenix stores traces in Docker volume:
```bash
docker volume inspect agentic-rag-system_phoenix_data
```

To clear Phoenix data:
```bash
docker-compose down
docker volume rm agentic-rag-system_phoenix_data
docker-compose up -d
```
