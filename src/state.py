"""Per-call session state, persisted in the call_sessions table.

Everything the business rules depend on (identity verification, cart, read-back status,
turn counters) lives here, in SQLite, never in the language model's memory.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from . import db

VERIFIED, NOT_VERIFIED, WRONG_PERSON = 1, 0, -1


def create_session(retailer_id: str, distributor_id: str) -> str:
    session_id = "S-" + uuid.uuid4().hex[:10].upper()
    db.execute(
        "INSERT INTO call_sessions (session_id, retailer_id, distributor_id) VALUES (?,?,?)",
        (session_id, retailer_id, distributor_id),
    )
    return session_id


def get(session_id: str) -> dict:
    row = db.query_one("SELECT * FROM call_sessions WHERE session_id=?", (session_id,))
    if row is None:
        raise KeyError(f"Unknown session {session_id}")
    row["cart"] = json.loads(row.pop("cart_json") or "{}")  # {sku_id: qty}
    return row


def update(session_id: str, **fields: Any) -> None:
    if "cart" in fields:
        fields["cart_json"] = json.dumps(fields.pop("cart"))
    cols = ", ".join(f"{k}=?" for k in fields)
    db.execute(f"UPDATE call_sessions SET {cols} WHERE session_id=?", (*fields.values(), session_id))


def begin_user_turn(session_id: str, low_confidence: bool) -> int:
    s = get(session_id)
    turn = s["user_turn"] + 1
    update(session_id, user_turn=turn, low_confidence_turn=int(low_confidence))
    return turn


def log_turn(session_id: str, role: str, content: str) -> None:
    db.execute("INSERT INTO call_turns (session_id, role, content) VALUES (?,?,?)", (session_id, role, content))


def transcript(session_id: str) -> list[dict]:
    return db.query(
        "SELECT role, content, created_at FROM call_turns WHERE session_id=? ORDER BY id", (session_id,)
    )
