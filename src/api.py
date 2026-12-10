"""FastAPI service + demo console.  Run:  uvicorn src.api:app --port 8000   then open http://localhost:8000/

Run a single worker: call state (conversation history) lives in this process's memory.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, db, state, tools, voice
from .models import ChatRequest, StartCallRequest

_agent = None
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.connect()
    yield


app = FastAPI(title="Marico AI Telecaller", version="0.3.0", lifespan=lifespan)


def agent():
    global _agent
    if _agent is None:
        from .agent import TelecallerAgent  # lazy: /retailers etc. work without a Gemini key

        try:
            _agent = TelecallerAgent()
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
    return _agent


class SessionRequest(BaseModel):
    session_id: str


# ------------------------------------------------------------------ info
@app.get("/health")
def health():
    model = _agent.model if _agent else config.GEMINI_MODEL
    return {"ok": True, "as_of_date": tools.as_of_date(), "gemini_model": model,
            "fallback_models": config.GEMINI_FALLBACK_MODELS, **voice.status()}


@app.get("/retailers")
def retailers(calling_window: str | None = None, limit: int = Query(20, ge=1, le=100), include_dnc: bool = False):
    """Dialer queue (most due first). include_dnc adds Do-Not-Call shops, flagged, for display only."""
    rows = tools.get_callable_retailers(calling_window, limit)
    for r in rows:
        r["do_not_call"] = False
    if include_dnc:
        rows = tools.get_dnc_retailers() + rows
    return rows


@app.get("/market-pulse")
def market_pulse():
    return tools.market_pulse()


@app.get("/session/{session_id}")
def session(session_id: str):
    snap = tools.session_snapshot(session_id)
    if snap.get("error") == "UNKNOWN_SESSION":
        raise HTTPException(404, "Unknown session")
    snap["transcript"] = state.transcript(session_id)
    snap["receipt"] = whatsapp_receipt(snap)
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


# ------------------------------------------------------------------ text mode (Phase 2)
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
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/end-call")
def end_call(req: SessionRequest):
    snap = tools.session_snapshot(req.session_id)
    if snap.get("error"):
        raise HTTPException(404, "Unknown session")
    if snap["status"] not in ("ENDED", "DNC"):
        tools.end_call(req.session_id, "OTHER", "Ended from console")
    return tools.session_snapshot(req.session_id)


# ------------------------------------------------------------------ voice mode (Phase 3)
@app.post("/voice/start-call")
async def voice_start_call(req: StartCallRequest):
    a = agent()
    try:
        sid, greeting = await run_in_threadpool(a.start_call, req.retailer_id, True)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    lang = a.language(sid)
    speech = await voice.synthesize(greeting, voice.reply_language(greeting, lang))
    snap = tools.session_snapshot(sid)
    return {"session_id": sid, "retailer": snap["retailer"], "language": lang, "reply_text": greeting,
            "gemini_model": a.model, **speech.as_dict(), "state": snap}


@app.post("/voice/turn")
async def voice_turn(
    session_id: str = Form(...),
    audio: UploadFile | None = File(None),
    text_override: str | None = Form(None),
    simulate_poor_line: bool = Form(False),
):
    a = agent()
    if session_id not in a._history:
        raise HTTPException(404, "Unknown or expired session (the server may have restarted).")

    if text_override and text_override.strip():
        transcript, detected, conf, conf_src = text_override.strip(), None, None, "typed"
    elif audio is not None:
        data = await audio.read()
        if not data:
            raise HTTPException(400, "Empty audio upload")
        try:
            t = await voice.transcribe(data, audio.filename or "turn.webm", audio.content_type or "audio/webm")
        except RuntimeError as exc:
            raise HTTPException(502, f"Speech-to-text failed: {exc}") from exc
        transcript, detected, conf, conf_src = t.text, t.language, t.asr_confidence, t.confidence_source
    else:
        raise HTTPException(400, "Send an audio file or text_override")
    if simulate_poor_line:
        conf, conf_src = min(conf if conf is not None else 1.0, 0.3), "simulated poor line"
    trusted = conf is None or conf >= config.ASR_CONFIDENCE_THRESHOLD
    if detected is None and conf_src == "typed":
        spoken = voice.typed_language(transcript, a.speaking(session_id))
    else:
        spoken = detected if trusted else None

    try:
        res = await run_in_threadpool(a.send_message, session_id, transcript, conf, spoken)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

    lang = voice.reply_language(res["reply"], a.language(session_id))
    speech = await voice.synthesize(res["reply"], lang) if res["reply"] else voice.Speech(None, None, "none", None, lang)
    snap = tools.session_snapshot(session_id)
    return {
        "transcript": transcript,
        "detected_language": detected or spoken,
        "asr_confidence": conf,
        "asr_confidence_source": conf_src,
        "low_confidence": conf is not None and conf < config.ASR_CONFIDENCE_THRESHOLD,
        "reply_text": res["reply"],
        "reply_language": lang,
        **speech.as_dict(),
        "cart": res["cart"],
        "readback_done": snap["readback_done"],
        "identity_verified": snap["identity_verified"],
        "crm_events": res["crm_events"],
        "tool_calls": res["tool_calls_made"],
        "final_order": res["final_order"],
        "call_ended": res["call_ended"],
        "outcome": res["outcome"],
        "gemini_model": res.get("model"),
        "sarvam_usage": voice.usage(),
        "receipt": whatsapp_receipt(snap),
        "state": snap,
    }


# ------------------------------------------------------------------ simulated WhatsApp confirmation
def whatsapp_receipt(snap: dict) -> dict | None:
    """Text of the confirmation a production system would send on WhatsApp. Simulated: nothing is sent."""
    r = snap.get("retailer") or {}
    to = r.get("contact_id", "")
    order = snap.get("final_order")
    if order:
        lines = ["✅ *Marico order confirmed*", f"{order['retailer_name']} ({order['retailer_id']})",
                 f"Order {order['order_id']}", ""]
        for i in order["items"]:
            lines.append(f"• {i['product_name']} {i['pack_size']} × {i['quantity']} = ₹{i['line_total_inr']:,.0f}")
        lines += ["", f"*Total: ₹{order['total_billing_value_inr']:,.0f}* (distributor billing price)",
                  f"Delivery by distributor {order['distributor_id']}.", "Reply HELP to talk to your sales rep."]
        return {"kind": "order", "to": to, "text": "\n".join(lines)}
    cb = [e for e in snap.get("crm_events", []) if e["event_type"] == "CALLBACK_SCHEDULED"]
    if cb:
        return {"kind": "callback", "to": to,
                "text": f"📞 *Marico callback scheduled*\n{r.get('name', '')}\nWe'll call you: {cb[-1]['callback_time']}"}
    return None


# The console. Mounted last so it never shadows the API routes above.
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="console")
