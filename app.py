"""FastAPI web server for the NovaDesk AI Customer Support Agent."""

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agent import ORDERS_DB, SupportAgent

app = FastAPI(title="NovaDesk AI Customer Support Agent", version="1.0.0")
agent = SupportAgent()
BASE_DIR = Path(__file__).parent


class ChatRequest(BaseModel):
    message: str
    customer: Optional[str] = "Web Visitor"


class TicketCreateRequest(BaseModel):
    subject: str
    priority: str = "normal"
    customer: str = "Web Visitor"


class TicketStatusUpdate(BaseModel):
    status: str


class KBArticleCreate(BaseModel):
    category: str
    title: str
    keywords: List[str]
    content: str


@app.get("/")
def serve_ui():
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        return {"message": "API running. Place index.html in the same folder to serve the web UI."}
    return FileResponse(index_path)


@app.get("/api/health")
def health():
    return {"status": "ok", "mode": "gemini" if agent._gemini_client else "offline_fallback"}


@app.post("/api/chat")
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    return agent.respond(req.message.strip(), customer=req.customer or "Web Visitor")


@app.get("/api/orders/{order_id}")
def get_order(order_id: str):
    order = agent.lookup_order(order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found.")
    return order


@app.get("/api/orders")
def list_orders():
    return list(ORDERS_DB.values())


@app.get("/api/tickets")
def list_tickets():
    return agent.tickets


@app.post("/api/tickets")
def create_ticket(req: TicketCreateRequest):
    return agent.create_ticket(req.subject, priority=req.priority, customer=req.customer)


@app.patch("/api/tickets/{ticket_id}")
def update_ticket_status(ticket_id: str, req: TicketStatusUpdate):
    for ticket in agent.tickets:
        if ticket["id"] == ticket_id:
            ticket["status"] = req.status
            return ticket
    raise HTTPException(status_code=404, detail="Ticket not found.")


@app.get("/api/kb")
def list_kb():
    return agent.kb


@app.post("/api/kb")
def add_kb_article(article: KBArticleCreate):
    new_entry = {
        "id": f"kb-{len(agent.kb) + 1:02d}",
        "category": article.category,
        "title": article.title,
        "keywords": article.keywords,
        "content": article.content,
    }
    agent.kb.append(new_entry)
    agent.save_kb()
    return new_entry


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
