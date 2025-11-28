# OpenWebUI Model Configuration Guide

## Problem
Models don't appear in the dropdown because OpenWebUI needs to be configured to use the backend API.

## Solution: Configure OpenAI Connection in OpenWebUI

### Step 1: Access OpenWebUI
```
Open: http://localhost:8080
```

### Step 2: Sign Up / Log In
- If first time: Click "Sign up" and create an account
- If already have account: Log in with your credentials

### Step 3: Go to Admin Panel
1. Click on your profile picture (top right)
2. Click "Admin Panel"
3. Navigate to "Settings" → "Connections"

### Step 4: Configure OpenAI Connection
1. Find the "OpenAI API" section
2. Configure:
   - **API Base URL**: `http://backend:8000`
   - **API Key**: `sk-dummy`
   - **Enable**: Toggle ON
3. Click "Save"

### Step 5: Verify Model Appears
1. Go back to main chat interface
2. Click on model dropdown (top of chat)
3. You should now see "gemma-3-4b" in the list
4. Select it

### Step 6: Test Chat
Send a query: "What is Docling according to the indexed documents?"

Expected: Response with citations from the RAG system

---

## Alternative: Add Model Via API (If Admin Access Available)

If you have admin API access, you can add the model programmatically:

```bash
# Get auth token first (requires login)
TOKEN="your-auth-token"

# Add OpenAI connection
curl -X POST http://localhost:8080/api/v1/auths/connections \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "type": "openai",
    "name": "Agentic RAG Backend",
    "url": "http://backend:8000",
    "key": "sk-dummy",
    "enabled": true
  }'
```

---

## Troubleshooting

### Model Still Not Appearing
1. **Refresh the page**: Hard refresh (Cmd+Shift+R / Ctrl+Shift+R)
2. **Check connection**: Admin Panel → Connections → Verify OpenAI is enabled
3. **Test backend**: `curl http://localhost:8000/v1/models`
4. **Check logs**: `docker logs rag-openwebui --tail 50`

### Can't Access Admin Panel
- Make sure you're logged in
- Click profile picture → Should see "Admin Panel" option
- If not visible, you may not be admin user (first signup usually becomes admin)

### Connection Error
- Verify backend is running: `curl http://localhost:8000/health`
- Check network: `docker network inspect agentic-rag-system_rag-network`
- Restart services: `docker-compose restart backend openwebui`

---

## Expected Result

Once configured:
- ✅ "gemma-3-4b" appears in model dropdown
- ✅ Can select model and start chatting
- ✅ Responses include citations from indexed documents
- ✅ Multi-turn conversations work with context
- ✅ LM Studio logs show /v1/responses calls with previous_response_id

---

## Quick Verification

After configuration, test with:
**Query**: "What are the requirements mentioned in the AI Case Study document?"

**Expected Response**: Should mention:
- Docling, LlamaIndex, Contextual RAG, etc.
- Include citations like [1], [2]
- Reference the indexed AI Case Study.pdf
