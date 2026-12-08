"""FastAPI service. Run:  uvicorn src.api:app --reload

Endpoints are what the Phase 3 UI / Sarvam voice bridge will call.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from . import db, state, tools
from .models import ChatRequest, StartCallRequest

_agent = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.connect()
    yield


app = FastAPI(title="Marico AI Telecaller", version="0.2.0", lifespan=lifespan)


def agent():
    global _agent
    if _agent is None:
        from .agent import TelecallerAgent  # imported lazily so /retailers works without an API key

        try:
            _agent = TelecallerAgent()
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
    return _agent


@app.get("/health")
def health():
    return {"ok": True, "as_of_date": tools.as_of_date()}


@app.get("/retailers")
def retailers(calling_window: str | None = None, limit: int = Query(20, ge=1, le=100)):
    """Dialer queue: callable retailers (Do-Not-Call excluded), most due first."""
    return tools.get_callable_retailers(calling_window, limit)


@app.post("/start-call")
def start_call(req: StartCallRequest):
    try:
        sid, greeting = agent().start_call(req.retailer_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"session_id": sid, "reply": greeting}


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        return agent().send_message(req.session_id, req.message, req.asr_confidence)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/session/{session_id}")
def session(session_id: str):
    snap = tools.session_snapshot(session_id)
    if snap.get("error") == "UNKNOWN_SESSION":
        raise HTTPException(404, "Unknown session")
    snap["transcript"] = state.transcript(session_id)
    return snap


@app.get("/orders")
def orders(limit: int = 50):
    rows = db.query("SELECT * FROM orders ORDER BY created_at DESC LIMIT ?", (limit,))
    return [tools._order_payload(r) for r in rows]


@app.get("/crm-events")
def crm_events(event_type: str | None = None, limit: int = 100):
    if event_type:
        return db.query("SELECT * FROM crm_events WHERE event_type=? ORDER BY event_id DESC LIMIT ?",
                        (event_type.upper(), limit))
    return db.query("SELECT * FROM crm_events ORDER BY event_id DESC LIMIT ?", (limit,))
