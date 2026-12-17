"""
AI Customer Support Agent Engine.

Supports two modes automatically:
1. Live LLM mode via Google Gemini (set GEMINI_API_KEY in your environment).
2. Deterministic offline fallback mode (keyword KB search + order lookup +
   sentiment analysis + automatic ticket escalation) when no API key is set.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).parent
KB_PATH = BASE_DIR / "knowledge_base.json"

# Simulated order database (replace with your SQL/CRM integration in production)
ORDERS_DB: Dict[str, Dict[str, Any]] = {
    "ORD-1042": {
        "order_id": "ORD-1042",
        "customer": "Aarav Sharma",
        "item": "Noise-Canceling Headphones Pro",
        "status": "In Transit",
        "carrier": "BlueDart Express",
        "tracking": "BD90238411",
        "eta": "2 business days",
        "total": "₹6,499",
    },
    "ORD-1088": {
        "order_id": "ORD-1088",
        "customer": "Priya Nair",
        "item": "Mechanical Keyboard (75%)",
        "status": "Delivered",
        "carrier": "Delhivery",
        "tracking": "DL44820193",
        "eta": "Delivered 2 days ago",
        "total": "₹4,250",
    },
    "ORD-1105": {
        "order_id": "ORD-1105",
        "customer": "Rohan Verma",
        "item": "USB-C 7-in-1 Hub",
        "status": "Processing",
        "carrier": "Pending Assignment",
        "tracking": "Not yet generated",
        "eta": "4-5 business days",
        "total": "₹1,899",
    },
}

POSITIVE_WORDS = {"thanks", "thank you", "great", "awesome", "helpful", "love", "perfect", "appreciate"}
NEGATIVE_WORDS = {
    "angry", "terrible", "worst", "broken", "damaged", "scam", "fraud", "furious",
    "unacceptable", "late", "delay", "delayed", "hate", "charged twice", "wrong", "missing",
}


class SupportAgent:
    """Tool-using customer support agent with KB retrieval and ticket creation."""

    def __init__(self, kb_path: Path = KB_PATH) -> None:
        self.kb_path = kb_path
        self.kb: List[Dict[str, Any]] = self._load_kb()
        self.tickets: List[Dict[str, Any]] = [
            {
                "id": "TKT-201",
                "customer": "Aarav Sharma",
                "subject": "Delivery update request for ORD-1042",
                "priority": "normal",
                "status": "open",
                "sentiment": "neutral",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        ]
        self._ticket_counter = 202
        self._gemini_client = self._init_gemini()

    def _load_kb(self) -> List[Dict[str, Any]]:
        if not self.kb_path.exists():
            return []
        return json.loads(self.kb_path.read_text(encoding="utf-8"))

    def save_kb(self) -> None:
        self.kb_path.write_text(json.dumps(self.kb, indent=2), encoding="utf-8")

    def _init_gemini(self) -> Optional[Any]:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return None
        try:
            from google import genai  # type: ignore

            return genai.Client(api_key=api_key)
        except Exception:
            return None

    # ---------- Agent Tools ----------

    def lookup_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        return ORDERS_DB.get(order_id.upper())

    def search_kb(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        q_lower = query.lower()
        q_tokens = set(re.findall(r"[a-z0-9]+", q_lower))
        scored = []
        for article in self.kb:
            keywords = {k.lower() for k in article.get("keywords", [])}
            text_tokens = set(
                re.findall(r"[a-z0-9]+", f"{article.get('title', '')} {article.get('content', '')}".lower())
            )
            score = 0
            for kw in keywords:
                if " " in kw and kw in q_lower:
                    score += 4
                elif kw in q_tokens:
                    score += 3
            score += len(q_tokens & text_tokens)
            if score > 0:
                scored.append((score, article))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def create_ticket(
        self,
        subject: str,
        priority: str = "normal",
        sentiment: str = "neutral",
        customer: str = "Web Visitor",
    ) -> Dict[str, Any]:
        ticket = {
            "id": f"TKT-{self._ticket_counter}",
            "customer": customer,
            "subject": subject[:120],
            "priority": priority,
            "status": "escalated" if priority == "high" else "open",
            "sentiment": sentiment,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._ticket_counter += 1
        self.tickets.insert(0, ticket)
        return ticket

    def analyze_sentiment(self, text: str) -> str:
        t = text.lower()
        neg = sum(1 for w in NEGATIVE_WORDS if w in t)
        pos = sum(1 for w in POSITIVE_WORDS if w in t)
        if neg > pos:
            return "negative"
        if pos > neg:
            return "positive"
        return "neutral"

    def detect_intent(self, text: str, has_order: bool) -> str:
        t = text.lower()
        if any(w in t for w in ("human", "agent", "representative", "manager", "escalate", "person")):
            return "human_escalation"
        if any(w in t for w in ("refund", "return", "damaged", "broken", "exchange", "cancel")):
            return "refund_or_return"
        if has_order or any(w in t for w in ("track", "order", "shipping", "delivery", "package", "status")):
            return "order_tracking"
        if any(w in t for w in ("password", "login", "reset", "locked", "2fa", "account")):
            return "account_access"
        if any(w in t for w in ("bill", "invoice", "charged", "double", "payment", "receipt")):
            return "billing"
        if any(w in t for w in ("warranty", "repair", "defective")):
            return "warranty"
        return "general_inquiry"

    # ---------- Main Orchestrator ----------

    def respond(self, message: str, customer: str = "Web Visitor") -> Dict[str, Any]:
        tool_calls: List[Dict[str, Any]] = []
        sentiment = self.analyze_sentiment(message)
        order_match = re.search(r"\bORD-\d{4}\b", message.upper())
        order_data = None

        if order_match:
            oid = order_match.group(0)
            order_data = self.lookup_order(oid)
            tool_calls.append({"tool": "lookup_order", "input": oid, "found": order_data is not None})

        intent = self.detect_intent(message, has_order=order_data is not None)
        kb_hits = self.search_kb(message, top_k=2)
        if kb_hits:
            tool_calls.append(
                {"tool": "search_kb", "input": message[:60], "matches": [h["title"] for h in kb_hits]}
            )

        created_ticket = None
        if intent == "human_escalation" or (
            sentiment == "negative" and any(w in message.lower() for w in ("damaged", "broken", "fraud", "charged twice", "wrong"))
        ):
            created_ticket = self.create_ticket(
                subject=message,
                priority="high",
                sentiment=sentiment,
                customer=customer,
            )
            tool_calls.append({"tool": "create_ticket", "ticket_id": created_ticket["id"], "priority": "high"})

        reply = self._generate_reply(message, intent, sentiment, order_data, kb_hits, created_ticket)
        return {
            "reply": reply,
            "intent": intent,
            "sentiment": sentiment,
            "tool_calls": tool_calls,
            "kb_matches": [h["title"] for h in kb_hits],
            "ticket": created_ticket,
            "mode": "gemini" if self._gemini_client else "offline_fallback",
        }

    def _generate_reply(
        self,
        message: str,
        intent: str,
        sentiment: str,
        order_data: Optional[Dict[str, Any]],
        kb_hits: List[Dict[str, Any]],
        ticket: Optional[Dict[str, Any]],
    ) -> str:
        if self._gemini_client:
            context_parts = [
                f"Customer message: {message}",
                f"Detected intent: {intent}",
                f"Sentiment: {sentiment}",
            ]
            if order_data:
                context_parts.append(f"Order record: {json.dumps(order_data)}")
            if kb_hits:
                context_parts.append(f"Knowledge base context: {json.dumps(kb_hits)}")
            if ticket:
                context_parts.append(f"Created escalation ticket: {json.dumps(ticket)}")
            prompt = (
                "You are NovaDesk AI, a concise, empathetic customer support agent. "
                "Answer strictly from the provided order record, knowledge base context, and ticket info. "
                "Never invent order dates, prices, or policies.\n\n" + "\n".join(context_parts)
            )
            try:
                response = self._gemini_client.models.generate_content(
                    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                    contents=prompt,
                )
                if getattr(response, "text", None):
                    return response.text.strip()
            except Exception:
                pass

        # Deterministic fallback response
        if order_data:
            base = (
                f"Here is the latest update for **{order_data['order_id']}** ({order_data['item']}): "
                f"status is **{order_data['status']}**, shipped via {order_data['carrier']} "
                f"(tracking: `{order_data['tracking']}`), ETA: {order_data['eta']}."
            )
            if ticket:
                base += f" I also escalated this with priority ticket **{ticket['id']}** so a specialist can help right away."
            return base

        if ticket:
            return (
                f"I'm sorry for the trouble! I've created priority ticket **{ticket['id']}** and routed it "
                "to a human specialist (available Mon–Sat, 9:00 AM–8:00 PM IST). Please share your order ID if you haven't already."
            )

        if kb_hits:
            top = kb_hits[0]
            return f"Based on **{top['title']}**: {top['content']}"

        return (
            "I'm happy to help! I can track orders (share an ID like `ORD-1042`), explain returns and "
            "warranties, assist with password resets, or escalate to a human specialist."
        )
