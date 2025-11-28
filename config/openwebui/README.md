# OpenWebUI Configuration

This directory contains configuration files for the OpenWebUI frontend.

## Files

### config.json
Main configuration file for OpenWebUI customization including:
- Application settings (name, theme)
- Model configuration (default model, available models)
- Chat settings (citations, memory, streaming)
- Feature flags (RAG, document upload, etc.)
- Backend connection (API base URL)
- UI preferences (dark mode, citations display)
- Agent configuration
- Observability settings

## Environment Variables

OpenWebUI is primarily configured via environment variables in docker-compose.yml:

```yaml
environment:
  - OPENAI_API_BASE_URL=http://backend:8000
  - OPENAI_API_KEY=sk-dummy
  - WEBUI_SECRET_KEY=<generated-secret>
  - WEBUI_NAME=Agentic RAG System
  - ENABLE_SIGNUP=true
  - DEFAULT_MODELS=gemma-3-4b
```

## Model Discovery

OpenWebUI discovers available models via the `/v1/models` endpoint on the backend.

Test:
```bash
curl http://localhost:8000/v1/models
```

## Customization

To customize OpenWebUI:
1. Edit `config.json` with your preferences
2. Restart OpenWebUI container:
   ```bash
   docker-compose restart openwebui
   ```

## Access

- **URL**: http://localhost:8080
- **Default**: No authentication required
- **First Use**: Sign up with any credentials

## Features Enabled

- ✅ RAG with citations
- ✅ Conversation memory
- ✅ Multi-agent processing
- ✅ Document context awareness
- ✅ Markdown rendering
- ✅ Dark theme
