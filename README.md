# NovaDesk AI Customer Support Agent (Python + FastAPI + Web UI)

## Quick Start (Local URL: http://localhost:8000)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Enable live Gemini responses by setting your API key:
   ```bash
   export GEMINI_API_KEY="your-api-key-here"
   ```
   Without an API key, the agent runs in **offline fallback mode** using the built-in tool pipeline (`lookup_order`, `search_kb`, `analyze_sentiment`, `create_ticket`).
3. Run the server:
   ```bash
   uvicorn app:app --reload --port 8000
   ```
4. Open `http://localhost:8000` in your browser.
   Interactive API docs are available at `http://localhost:8000/docs`.

## Files
- `app.py` — FastAPI backend (`/api/chat`, `/api/orders`, `/api/tickets`, `/api/kb`)
- `agent.py` — Customer support agent with Gemini API + deterministic tool-calling fallback
- `knowledge_base.json` — Editable FAQ & policy knowledge base
- `index.html` — Single-file responsive web interface
- `requirements.txt` — Python dependencies
