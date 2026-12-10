"""Deterministic backend tools.

The language model decides *what to say*; these functions decide *what is true*.
All arithmetic, stock checks, privacy gating, unit conversion and order creation
happen here, so the model cannot get them wrong.

Every tool returns a JSON-serialisable dict. Errors are returned (not raised) as
{"ok": False, "error": CODE, "message": ...} so the model can recover in conversation.
"""
from __future__ import annotations

import difflib
import json
import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from . import config, db, state
from .models import CALL_OUTCOMES, CRM_EVENT_TYPES

LOW_STOCK_THRESHOLD = 20  # matches the workbook: "Low stock" rows are all <= 20 units


# ----------------------------------------------------------------------------- helpers
def _err(code: str, message: str, **extra: Any) -> dict:
    return {"ok": False, "error": code, "message": message, **extra}


def as_of_date() -> str:
    row = db.query_one("SELECT value FROM meta WHERE key='as_of_date'")
    return row["value"] if row else datetime.now().date().isoformat()


def _retailer(retailer_id: str) -> dict | None:
    return db.query_one(
        """SELECT m.*, p.Preferred_Calling_Window, p.Preferred_Brands, p.Purchase_Frequency_Days,
                  p.Typical_Order_Value_INR, p.Cross_Sell_Opportunity, p.Do_Not_Call_Flag
           FROM Retailer_Master m JOIN Retailer_Preferences p USING (Retailer_ID)
           WHERE m.Retailer_ID = ?""",
        (retailer_id,),
    )


def _product(sku_id: str) -> dict | None:
    return db.query_one("SELECT * FROM Product_Master WHERE SKU_ID = ?", (sku_id.strip().upper(),))


def _stock(distributor_id: str, sku_id: str) -> dict:
    row = db.query_one(
        "SELECT Available_Stock_Units, Stock_Status, Last_Updated FROM Distributor_Inventory "
        "WHERE Distributor_ID=? AND SKU_ID=?",
        (distributor_id, sku_id),
    )
    # A distributor-SKU pair with no inventory row is treated as zero stock, never as unlimited.
    return row or {"Available_Stock_Units": 0, "Stock_Status": "Not stocked", "Last_Updated": None}


def _stock_status(units: int) -> str:
    if units <= 0:
        return "Out of stock"
    return "Low stock" if units <= LOW_STOCK_THRESHOLD else "Available"


def pack_base(pack_size: str) -> tuple[float, str] | None:
    """'500 ml' -> (500, 'ml'); '1 litre' -> (1000, 'ml'); '1 kg' -> (1000, 'g')."""
    m = re.match(r"\s*([\d.]+)\s*([a-zA-Z]+)", pack_size or "")
    if not m:
        return None
    value, unit = float(m.group(1)), m.group(2).lower()
    if unit in ("l", "ltr", "litre", "liter", "litres", "liters"):
        return value * 1000, "ml"
    if unit == "ml":
        return value, "ml"
    if unit in ("kg", "kilo", "kgs"):
        return value * 1000, "g"
    if unit in ("g", "gm", "gms", "gram", "grams"):
        return value, "g"
    return None


def suggested_quantity(avg_monthly: float, frequency_days: float) -> int:
    """Units to cover the retailer until their next usual order: avg daily offtake x order cycle."""
    freq = frequency_days if frequency_days and frequency_days > 0 else 30
    return max(1, round((avg_monthly or 0) * freq / 30))


def days_of_cover(last_qty: float, avg_monthly: float) -> float:
    """How many days the last order should last at the retailer's average offtake."""
    if not avg_monthly:
        return math.inf
    return (last_qty or 0) / (avg_monthly / 30)


def _session(session_id: str) -> dict | None:
    try:
        return state.get(session_id)
    except KeyError:
        return None


def _gate(session_id: str, need_verified: bool = True) -> tuple[dict | None, dict | None]:
    """Common checks. Returns (session, error)."""
    s = _session(session_id)
    if s is None:
        return None, _err("UNKNOWN_SESSION", "No such call session.")
    if s["status"] == "DNC":
        return s, _err("CALL_CLOSED_DNC", "Retailer asked not to be called. Close the call politely.")
    if s["status"] == "ENDED":
        return s, _err("CALL_ENDED", "This call has already ended.")
    if need_verified and s["identity_verified"] != state.VERIFIED:
        return s, _err(
            "IDENTITY_NOT_VERIFIED",
            "You are not yet confirmed to be speaking with the retailer/owner. Do not share any "
            "account, order or purchase information. Ask politely whether you are speaking with the owner.",
        )
    return s, None


def cart_view(session: dict) -> dict:
    lines, total, units = [], 0.0, 0
    for sku_id, qty in session["cart"].items():
        p = _product(sku_id)
        price = float(p["Distributor_Billing_Price_INR"])
        line_total = round(price * qty, 2)
        lines.append(
            {
                "sku_id": sku_id,
                "product_name": p["Product_Name"],
                "pack_size": p["Pack_Size"],
                "selling_unit": p["Selling_Unit"],
                "quantity": qty,
                "unit_billing_price_inr": price,
                "mrp_inr": p["MRP_INR"],
                "retailer_margin_per_unit_inr": p["MRP_INR"] - p["Distributor_Billing_Price_INR"],
                "line_total_inr": line_total,
            }
        )
        total += line_total
        units += qty
    return {"lines": lines, "total_units": units, "grand_total_inr": round(total, 2)}


def _sku_card(p: dict, distributor_id: str, history: dict | None = None) -> dict:
    st = _stock(distributor_id, p["SKU_ID"])
    card = {
        "sku_id": p["SKU_ID"],
        "brand": p["Brand"],
        "product_name": p["Product_Name"],
        "pack_size": p["Pack_Size"],
        "category": p["Category"],
        "selling_unit": p["Selling_Unit"],
        "billing_price_inr": p["Distributor_Billing_Price_INR"],
        "mrp_inr": p["MRP_INR"],
        "retailer_margin_per_unit_inr": p["MRP_INR"] - p["Distributor_Billing_Price_INR"],
        "available_stock_units": st["Available_Stock_Units"],
        "stock_status": st["Stock_Status"],
    }
    if history is not None:
        card["bought_before"] = bool(history)
        if history:
            card["last_order_qty"] = history["Last_Order_Quantity_Units"]
            card["days_since_last_order"] = history["Days_Since_Last_Order"]
    return card


def _history(retailer_id: str) -> dict[str, dict]:
    rows = db.query("SELECT * FROM Purchase_History WHERE Retailer_ID=?", (retailer_id,))
    return {r["SKU_ID"]: r for r in rows}


# ----------------------------------------------------------------------- call lifecycle
def open_session(retailer_id: str) -> dict:
    """Create a call session. Refuses retailers flagged Do-Not-Call (the R001 trap)."""
    r = _retailer(retailer_id.strip().upper())
    if r is None:
        return _err("UNKNOWN_RETAILER", f"No retailer {retailer_id}.")
    if r["Do_Not_Call_Flag"] == "Yes":
        return _err("DO_NOT_CALL", f"{r['Retailer_ID']} is on the do-not-call list; outbound call blocked.")
    sid = state.create_session(r["Retailer_ID"], r["Distributor_ID"])
    return {
        "ok": True,
        "session_id": sid,
        "retailer_id": r["Retailer_ID"],
        # Only what is needed to greet and verify -- no purchase or account data.
        "retailer_name": r["Retailer_Name"],
        "preferred_language": r["Preferred_Language"],
    }


# --------------------------------------------------------------------------- tool 1
def get_callable_retailers(calling_window: str | None = None, limit: int = 20) -> list[dict]:
    """Dialer queue: who to call, in what order. Not exposed to the in-call LLM.

    Ranking (explained in README "When to call"):
      due_ratio      = days since the retailer's most recent order / their usual order cycle
      due_skus       = SKUs whose last order should be used up (days since >= days of cover)
      due_value_inr  = value of suggested refills for due SKUs that the distributor can supply
    Sort by due_ratio, then due_value_inr. Do-Not-Call retailers and retailers who already
    ordered through this channel today are excluded.
    """
    rows = db.query(
        """SELECT m.Retailer_ID, m.Retailer_Name, m.City, m.Preferred_Language, m.Distributor_ID,
                  p.Preferred_Calling_Window, p.Purchase_Frequency_Days, p.Typical_Order_Value_INR
           FROM Retailer_Master m JOIN Retailer_Preferences p USING (Retailer_ID)
           WHERE COALESCE(p.Do_Not_Call_Flag,'No') <> 'Yes'
             AND m.Retailer_ID NOT IN (SELECT retailer_id FROM orders WHERE date(created_at)=date('now'))"""
    )
    if calling_window:
        rows = [r for r in rows if r["Preferred_Calling_Window"] == calling_window.strip()]

    ph = db.query(
        """SELECT h.*, pm.Distributor_Billing_Price_INR AS price, COALESCE(i.Available_Stock_Units,0) AS stock
           FROM Purchase_History h
           JOIN Product_Master pm USING (SKU_ID)
           JOIN Retailer_Master m USING (Retailer_ID)
           LEFT JOIN Distributor_Inventory i ON i.Distributor_ID=m.Distributor_ID AND i.SKU_ID=h.SKU_ID"""
    )
    by_r: dict[str, list[dict]] = {}
    for h in ph:
        by_r.setdefault(h["Retailer_ID"], []).append(h)

    out = []
    for r in rows:
        hist = by_r.get(r["Retailer_ID"], [])
        freq = r["Purchase_Frequency_Days"] or 30
        min_days = min((h["Days_Since_Last_Order"] for h in hist), default=0)
        due = [
            h for h in hist
            if h["Days_Since_Last_Order"] >= days_of_cover(h["Last_Order_Quantity_Units"], h["Average_Monthly_Quantity_Units"])
        ]
        due_value = sum(
            min(suggested_quantity(h["Average_Monthly_Quantity_Units"], freq), h["stock"]) * h["price"] for h in due
        )
        out.append(
            {
                "retailer_id": r["Retailer_ID"],
                "retailer_name": r["Retailer_Name"],
                "city": r["City"],
                "language": r["Preferred_Language"],
                "calling_window": r["Preferred_Calling_Window"],
                "days_since_last_order": min_days,
                "purchase_frequency_days": freq,
                "due_ratio": round(min_days / freq, 2),
                "due_sku_count": len(due),
                "due_value_inr": round(due_value, 2),
                "typical_order_value_inr": r["Typical_Order_Value_INR"],
            }
        )
    out.sort(key=lambda x: (x["due_ratio"], x["due_value_inr"]), reverse=True)
    return out[: max(1, int(limit))]


# --------------------------------------------------------------------------- tool 2
def verify_retailer(session_id: str, confirmed: bool) -> dict:
    s, e = _gate(session_id, need_verified=False)
    if e:
        return e
    if confirmed:
        state.update(session_id, identity_verified=state.VERIFIED)
        return {"ok": True, "identity_verified": True,
                "next": "Ask if they have two minutes, then call get_retailer_profile."}
    state.update(session_id, identity_verified=state.WRONG_PERSON, outcome="WRONG_PERSON")
    return {
        "ok": True,
        "identity_verified": False,
        "next": "Apologise for the disturbance. Do NOT mention any orders, products bought, amounts or "
                "account details. You may ask for a good time to reach the owner, then end the call.",
    }


# --------------------------------------------------------------------------- tool 3
CROSS_SELL_TARGETS: dict[str, list[str]] = {
    "Parachute 200 ml to 500 ml trade-up": ["P001"],
    "Saffola Gold replenishment": ["P006", "P007"],
    "Saffola Oats cross-sell": ["P009", "P010", "P011"],
    "Livon / Set Wet personal care cross-sell": ["P012", "P013", "P014", "P015"],
}


def _resolve_cross_sell(label: str | None, retailer: dict, hist: dict[str, dict]) -> dict | None:
    """Turn the free-text Cross_Sell_Opportunity label into one concrete, in-stock SKU.

    The labels in the workbook are noisy (e.g. every "Saffola Oats cross-sell" retailer already
    buys oats), so we check purchase history and frame the pitch accordingly.
    """
    if not label or label == "No clear opportunity":
        return None
    targets = CROSS_SELL_TARGETS.get(label)
    if not targets:
        return None
    dist = retailer["Distributor_ID"]
    in_stock = [t for t in targets if _stock(dist, t)["Available_Stock_Units"] > 0]
    if not in_stock:
        return None  # never pitch something the distributor cannot supply

    if label.startswith("Parachute 200 ml"):
        if "P002" not in hist:
            return None  # trade-up only makes sense if they currently buy the 200 ml pack
        sku, framing = "P001", "trade_up"
    elif "replenishment" in label.lower() and any(t in hist for t in in_stock):
        # a replenishment opportunity: top up the pack they already buy
        sku = max((t for t in in_stock if t in hist), key=lambda t: hist[t]["Average_Monthly_Quantity_Units"])
        framing = "already_buys_top_up"
    else:
        new = [t for t in in_stock if t not in hist]
        if new:
            sku, framing = new[0], "new_to_retailer"
        else:
            # already buys all of them: suggest topping up the one with the most offtake
            sku = max(in_stock, key=lambda t: hist[t]["Average_Monthly_Quantity_Units"])
            framing = "already_buys_top_up"

    p = _product(sku)
    stock = _stock(dist, sku)["Available_Stock_Units"]
    if framing == "already_buys_top_up":
        qty = suggested_quantity(hist[sku]["Average_Monthly_Quantity_Units"], retailer["Purchase_Frequency_Days"])
    else:  # trial order worth roughly Rs 500
        qty = max(1, min(12, math.ceil(500 / p["Distributor_Billing_Price_INR"])))
    card = _sku_card(p, dist, hist.get(sku))
    card.update(
        {
            "opportunity_label": label,
            "framing": framing,
            "suggested_qty": min(qty, stock),
            "pitch_rule": "Pitch at most once, only after the main order is captured; accept a no gracefully.",
        }
    )
    if framing == "trade_up":
        small = _product("P002")
        card["margin_note"] = (
            f"500 ml margin Rs {p['MRP_INR'] - p['Distributor_Billing_Price_INR']} per unit vs "
            f"Rs {small['MRP_INR'] - small['Distributor_Billing_Price_INR']} on 200 ml"
        )
    return card


def get_retailer_profile(session_id: str) -> dict:
    s, e = _gate(session_id)
    if e:
        return e
    r = _retailer(s["retailer_id"])
    hist = _history(r["Retailer_ID"])
    freq = r["Purchase_Frequency_Days"]

    due, regular, unavailable = [], [], []
    for sku, h in hist.items():
        p = _product(sku)
        card = _sku_card(p, r["Distributor_ID"], h)
        avail = card["available_stock_units"]
        sugg = suggested_quantity(h["Average_Monthly_Quantity_Units"], freq)
        card.update(
            {
                "previous_order_qty": h["Previous_Order_Quantity_Units"],
                "avg_monthly_qty": h["Average_Monthly_Quantity_Units"],
                "suggested_qty": min(sugg, avail),
                "suggested_qty_capped_by_stock": sugg > avail,
            }
        )
        if avail <= 0:
            unavailable.append({k: card[k] for k in ("sku_id", "product_name", "pack_size")})
            continue
        cover = days_of_cover(h["Last_Order_Quantity_Units"], h["Average_Monthly_Quantity_Units"])
        card["likely_running_low"] = h["Days_Since_Last_Order"] >= cover
        (due if card["likely_running_low"] else regular).append(card)

    value = lambda c: c["avg_monthly_qty"] * c["billing_price_inr"]  # noqa: E731
    due.sort(key=value, reverse=True)
    regular.sort(key=value, reverse=True)
    keep = ("sku_id", "product_name", "pack_size", "selling_unit", "billing_price_inr",
            "retailer_margin_per_unit_inr", "available_stock_units", "stock_status", "last_order_qty",
            "previous_order_qty", "days_since_last_order", "suggested_qty", "suggested_qty_capped_by_stock")
    due = [{k: c[k] for k in keep} for c in due]

    last_date = max((h["Order_Date"] for h in hist.values()), default=None)
    last_order = [
        {"sku_id": k, "product_name": _product(k)["Product_Name"], "pack_size": _product(k)["Pack_Size"],
         "qty": h["Last_Order_Quantity_Units"]}
        for k, h in hist.items() if h["Order_Date"] == last_date
    ]

    cross_sell = _resolve_cross_sell(r["Cross_Sell_Opportunity"], r, hist)
    if cross_sell:  # pitched once, after the main order -- so keep it out of the opening suggestions
        due = [c for c in due if c["sku_id"] != cross_sell["sku_id"]]
        regular = [c for c in regular if c["sku_id"] != cross_sell["sku_id"]]

    return {
        "ok": True,
        "as_of_date": as_of_date(),
        "retailer": {
            "retailer_id": r["Retailer_ID"],
            "name": r["Retailer_Name"],
            "city": r["City"],
            "state": r["State"],
            "preferred_language": r["Preferred_Language"],
            "outlet_type": r["Outlet_Type"],
            "segment": r["Retailer_Segment"],
            "distributor_id": r["Distributor_ID"],
            "preferred_brands": r["Preferred_Brands"],
            "usual_order_cycle_days": freq,
            "typical_order_value_inr": r["Typical_Order_Value_INR"],
        },
        "replenishment_suggestions": due[:4],
        "other_regular_skus": [
            {k: c[k] for k in ("sku_id", "product_name", "pack_size", "last_order_qty", "days_since_last_order",
                               "available_stock_units")}
            for c in regular[:4]
        ],
        "unavailable_at_distributor": unavailable,
        "most_recent_order": {"date": last_date, "lines": last_order},
        "cross_sell": cross_sell,
    }


# --------------------------------------------------------------------------- tool 4
_ALIASES = {
    "parachut": "parachute", "parashoot": "parachute", "pairashoot": "parachute", "parasut": "parachute",
    "safola": "saffola", "saffolla": "saffola", "safolla": "saffola", "setwet": "set wet", "set-wet": "set wet",
    "nariyal": "coconut", "naariyal": "coconut", "tel": "oil", "tail": "oil", "oat": "oats", "jel": "gel",
    "deo": "deodorant", "shahad": "honey", "shehad": "honey", "madhu": "honey", "advanced": "advansed",
    "jasmin": "jasmine", "chhota": "small", "chota": "small", "chhoti": "small", "choti": "small",
    "bada": "big", "badi": "big", "large": "big", "bara": "big", "livon": "livon", "nihar": "nihar",
    "aloevera": "aloe vera", "peanutbutter": "peanut butter",
}
_STOP = {"ka", "ki", "ke", "wala", "wali", "wale", "the", "of", "a", "pack", "packet", "bottle", "piece",
         "pieces", "dabba", "and", "aur", "marico"}
_PACK_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|l|ltr|litre|liter|litres|liters|g|gm|gms|gram|grams|kg|kilo)\b")
# Pack sizes as speech recognition may write them in Hindi script (digits may be Devanagari too).
_PACK_SPOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(एमएल|मिली|मि\.ली\.|लीटर|लिटर|ग्राम|किलो|किग्रा|ml|l|ltr|litre|liter|litres|liters|g|gm|gms|gram|grams|kg|kilo)(?![a-z])", re.IGNORECASE)
_SPOKEN_UNITS = {"एमएल": "ml", "मिली": "ml", "मि.ली.": "ml", "लीटर": "litre", "लिटर": "litre", "ग्राम": "g",
                 "किलो": "kg", "किग्रा": "kg"}


def _packs_said_in_call(session_id: str) -> set | None:
    """Pack sizes the retailer or the agent has actually said aloud in this call. None when there is no
    transcript (tools called directly, e.g. tests), in which case the check is skipped."""
    rows = db.query("SELECT role, content FROM call_turns WHERE session_id=? AND role IN ('retailer','agent')",
                    (session_id,))
    if not any(r["role"] == "retailer" for r in rows):
        return None
    said = set()
    for r in rows:
        for num, unit in _PACK_SPOKEN_RE.findall(r["content"]):
            unit = _SPOKEN_UNITS.get(unit, unit.lower())
            try:
                pb = pack_base(f"{float(num)} {unit}")
            except ValueError:
                pb = None
            if pb:
                said.add(pb)
    return said


def _norm_tokens(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text)
    out: list[str] = []
    for w in words:
        out.extend(_ALIASES.get(w, w).split())
    return [w for w in out if w not in _STOP]


def search_sku_and_stock(session_id: str, query: str, requested_qty: float | None = None) -> dict:
    s, e = _gate(session_id)
    if e:
        return e
    q = (query or "").strip()
    products = db.query("SELECT * FROM Product_Master")
    hist = _history(s["retailer_id"])

    said = _packs_said_in_call(session_id)
    unsaid_note = ("The retailer has not said a pack size in this call. Do not pick one: ask which pack "
                   "they want (offer the one they bought before first).")

    direct = [p for p in products if p["SKU_ID"].lower() == q.lower()]
    if direct:
        p0 = direct[0]
        siblings = [p for p in products if p["Product_Name"] == p0["Product_Name"]]
        if said is not None and len(siblings) > 1 and pack_base(p0["Pack_Size"]) not in said:
            cards = [_sku_card(p, s["distributor_id"], hist.get(p["SKU_ID"]))
                     for p in sorted(siblings, key=lambda p: (p["SKU_ID"] not in hist, p["SKU_ID"]))]
            return {"ok": True, "query": q, "is_ambiguous": True, "instruction": unsaid_note, "notes": [unsaid_note],
                    "candidates": cards}
        card = _sku_card(p0, s["distributor_id"], hist.get(p0["SKU_ID"]))
        _record_unmet_demand(s, card, requested_qty)
        return {"ok": True, "query": q, "is_ambiguous": False, "candidates": [card]}

    m = _PACK_RE.search(q.lower())
    q_pack = pack_base(f"{m.group(1)} {m.group(2)}") if m else None
    tokens = [t for t in _norm_tokens(_PACK_RE.sub(" ", q.lower())) if not t.replace(".", "").isdigit()]
    wants_small, wants_big = "small" in tokens, "big" in tokens
    tokens = [t for t in tokens if t not in ("small", "big")]

    scored = []
    for p in products:
        brand = set(_norm_tokens(p["Brand"]))
        name = set(_norm_tokens(p["Product_Name"])) - brand
        cat = set(_norm_tokens(p["Category"]))
        score = 0.0
        for t in tokens:
            if t in brand:
                score += 3
            elif t in name:
                score += 1.5
            elif t in cat:
                score += 1
            else:  # tolerate small spelling slips from speech-to-text
                close = difflib.get_close_matches(t, list(brand | name | cat), n=1, cutoff=0.8)
                score += 1 if close else 0
        scored.append((score, p))

    best = max(sc for sc, _ in scored)
    if best <= 0:
        names = sorted({f"{p['Product_Name']} {p['Pack_Size']}" for p in products})
        return _err("NO_MATCH", f"No product matched '{q}'. Ask the retailer to name the brand and product.",
                    catalogue=names)
    cands = [p for sc, p in scored if sc == best]

    notes = []
    if q_pack and said is not None and q_pack not in said:
        # The model added a pack size nobody said ("chhoti bottle" became "500 ml"): don't narrow on it.
        notes.append(unsaid_note)
        q_pack = None
    if q_pack:
        exact = [p for p in cands if pack_base(p["Pack_Size"]) == q_pack]
        if exact:
            cands = exact
        else:
            notes.append(
                f"No pack of {m.group(0)} exists for this product; the number may be a total quantity. "
                "Available packs are listed below - confirm pack and count."
            )
    elif wants_small or wants_big:
        liquids = [p for p in cands if (pack_base(p["Pack_Size"]) or (0, ""))[1] == "ml"] or cands
        sizes = [pack_base(p["Pack_Size"])[0] for p in liquids]
        target = min(sizes) if wants_small else max(sizes)
        cands = [p for p in liquids if pack_base(p["Pack_Size"])[0] == target]

    cands.sort(key=lambda p: (p["SKU_ID"] not in hist, p["SKU_ID"]))  # retailer's usual SKU first
    cards = [_sku_card(p, s["distributor_id"], hist.get(p["SKU_ID"])) for p in cands[:6]]
    if any(c["brand"] == "Saffola" and c["product_name"] == "Saffola Gold" for c in cards):
        notes.append("Data rule: 'N litres of Saffola Gold' means N x 1-litre packs (P006) unless the retailer "
                     "asks for 5-litre packs. Pass unit='litre' to update_cart to convert safely.")
    ambiguous = len(cards) > 1
    if not ambiguous:
        _record_unmet_demand(s, cards[0], requested_qty)
    return {
        "ok": True,
        "query": q,
        "is_ambiguous": ambiguous,
        "instruction": "Several SKUs match - ask the retailer which pack/variant before adding." if ambiguous else None,
        "notes": notes,
        "candidates": cards,
    }


# --------------------------------------------------------------------------- tool 5
_UNDEFINED_UNITS = {"box", "case", "carton", "peti", "other"}


def _to_selling_units(p: dict, quantity: float, unit: str) -> tuple[int | None, dict | None]:
    unit = (unit or "unit").lower()
    if unit in _UNDEFINED_UNITS:
        return None, _err(
            "UNIT_CLARIFICATION_NEEDED",
            f"No {unit}-to-{p['Selling_Unit']} conversion exists in the data. Do not guess. Ask the retailer "
            f"how many {p['Selling_Unit']}s they want.",
            selling_unit=p["Selling_Unit"],
        )
    if unit == "unit":
        units = quantity
    elif unit == "dozen":
        units = quantity * 12
    elif unit in ("litre", "ml", "kg", "g"):
        pb = pack_base(p["Pack_Size"])
        req = pack_base(f"{quantity} {unit}")
        if not pb or not req or pb[1] != req[1]:
            return None, _err("UNIT_MISMATCH", f"{p['Product_Name']} {p['Pack_Size']} is not sold by {unit}.")
        units = req[0] / pb[0]
        if abs(units - round(units)) > 1e-9:
            return None, _err(
                "QUANTITY_CLARIFICATION_NEEDED",
                f"{quantity} {unit} is not a whole number of {p['Pack_Size']} packs. Ask how many packs.",
            )
    else:
        return None, _err("BAD_UNIT", f"Unknown unit {unit}.")
    if abs(units - round(units)) > 1e-9 or round(units) <= 0:
        return None, _err("BAD_QUANTITY", "Quantity must be a positive whole number of selling units.")
    return int(round(units)), None


def _alternatives(distributor_id: str, p: dict, min_units: int, exclude: set[str]) -> list[dict]:
    """In-stock substitutes: same product other pack, then same brand+category, then same category."""
    products = db.query("SELECT * FROM Product_Master")
    tiers = [
        lambda r: r["Product_Name"] == p["Product_Name"],
        lambda r: r["Brand"] == p["Brand"] and r["Category"] == p["Category"],
        lambda r: r["Category"] == p["Category"],
    ]
    seen, out = set(exclude) | {p["SKU_ID"]}, []
    for tier in tiers:
        rows = [r for r in products if tier(r)]
        rows.sort(key=lambda r: -_stock(distributor_id, r["SKU_ID"])["Available_Stock_Units"])
        for r in rows:
            if r["SKU_ID"] in seen:
                continue
            seen.add(r["SKU_ID"])
            st = _stock(distributor_id, r["SKU_ID"])["Available_Stock_Units"]
            if st > 0:
                c = _sku_card(r, distributor_id)
                c["covers_full_request"] = st >= min_units
                out.append(c)
            if len(out) >= 2:
                return out
    return out


def _record_unmet_demand(s: dict, card: dict, requested_qty: float | None) -> None:
    """A clearly identified SKU the distributor can't fully supply is lost demand, even if the agent
    never tries to add it to the cart (it may just tell the retailer after seeing the stock)."""
    available = card["available_stock_units"]
    req = int(requested_qty) if requested_qty and requested_qty > 0 else None
    if available <= 0 or (req is not None and req > available):
        _log_stockout(s, card["sku_id"], req, available)


def _log_stockout(s: dict, sku_id: str, requested: int | None, available: int) -> None:
    existing = db.query_one(
        "SELECT event_id FROM crm_events WHERE session_id=? AND event_type='LOST_SALES_STOCKOUT' AND sku_id=?",
        (s["session_id"], sku_id),
    )
    note = (f"Requested {requested if requested is not None else 'unspecified qty'}, "
            f"distributor {s['distributor_id']} has {available}")
    if existing:
        if requested is None:
            return  # already recorded; a later search without a quantity adds nothing
        db.execute("UPDATE crm_events SET requested_qty=?, available_qty=?, notes=? WHERE event_id=?",
                   (requested, available, note, existing["event_id"]))
    else:
        db.execute(
            "INSERT INTO crm_events (session_id, retailer_id, event_type, notes, sku_id, requested_qty, available_qty)"
            " VALUES (?,?,?,?,?,?,?)",
            (s["session_id"], s["retailer_id"], "LOST_SALES_STOCKOUT", note, sku_id, requested, available),
        )


def update_cart(session_id: str, action: str, sku_id: str, quantity: float = 0, unit: str = "unit") -> dict:
    s, e = _gate(session_id)
    if e:
        return e
    if s["order_id"]:
        return _err("ORDER_ALREADY_PLACED", "This call's order is already finalised.")
    action = (action or "").lower()
    if action == "update":
        action = "set"
    if action not in ("add", "set", "remove"):
        return _err("BAD_ACTION", "action must be add, set or remove.")
    if action != "remove" and s["low_confidence_turn"]:
        return _err(
            "LOW_CONFIDENCE_TURN",
            "The speech recognition for this turn was unreliable. Repeat back what you heard and ask the "
            "retailer to confirm before changing the order.",
        )
    p = _product(sku_id or "")
    if p is None:
        return _err("UNKNOWN_SKU", f"{sku_id} is not a valid SKU. Use search_sku_and_stock first.")
    sku = p["SKU_ID"]
    cart = dict(s["cart"])

    if action == "remove":
        if sku not in cart:
            return _err("NOT_IN_CART", f"{sku} is not in the order.", cart=cart_view(s))
        cart.pop(sku)
    else:
        units, uerr = _to_selling_units(p, quantity, unit)
        if uerr:
            return uerr
        new_qty = cart.get(sku, 0) + units if action == "add" else units
        if new_qty < (p["MOQ_Units"] or 1):
            return _err("BELOW_MOQ", f"Minimum order is {p['MOQ_Units']} {p['Selling_Unit']}.")
        available = _stock(s["distributor_id"], sku)["Available_Stock_Units"]
        if new_qty > available:
            _log_stockout(s, sku, new_qty, available)
            return {
                "ok": False,
                "error": "OUT_OF_STOCK" if available <= 0 else "INSUFFICIENT_STOCK",
                "sku_id": sku,
                "product": f"{p['Product_Name']} {p['Pack_Size']}",
                "requested_qty": new_qty,
                "available_stock": available,
                "message": (
                    "Not available at the distributor right now." if available <= 0 else
                    f"Only {available} {p['Selling_Unit']}s available. Tell the retailer and ask whether to "
                    f"take {available} now (balance on follow-up) or change the quantity."
                ),
                "alternatives": _alternatives(s["distributor_id"], p, new_qty - max(available, 0), set(cart)),
                "cart": cart_view(s),
            }
        cart[sku] = new_qty

    version = s["cart_version"] + 1
    state.update(session_id, cart=cart, cart_version=version)
    s["cart"] = cart
    return {"ok": True, "action": action, "sku_id": sku, "cart_version": version, "cart": cart_view(s),
            "next": "Before finalising, call read_back_order and read the full order to the retailer."}


# --------------------------------------------------------------------------- tool 6
def log_crm_event(session_id: str, event_type: str, notes: str, callback_time: str | None = None) -> dict:
    s, e = _gate(session_id, need_verified=False)
    if e and e["error"] != "CALL_ENDED":
        return e
    event_type = (event_type or "").upper().strip()
    if event_type not in CRM_EVENT_TYPES:
        return _err("BAD_EVENT_TYPE", f"event_type must be one of {list(CRM_EVENT_TYPES)}")
    if event_type == "CALLBACK_SCHEDULED" and not callback_time:
        return _err("CALLBACK_TIME_REQUIRED", "Ask the retailer for a callback time first.")
    verified = s["identity_verified"] == state.VERIFIED
    if not verified:
        notes = f"[identity not verified] {notes}"

    event_id = db.execute(
        "INSERT INTO crm_events (session_id, retailer_id, event_type, notes, callback_time) VALUES (?,?,?,?,?)",
        (session_id, s["retailer_id"], event_type, notes, callback_time),
    )
    result: dict[str, Any] = {"ok": True, "event_id": event_id, "event_type": event_type}

    if event_type == "DNC_REQUEST":
        if verified:
            db.execute("UPDATE Retailer_Preferences SET Do_Not_Call_Flag='Yes' WHERE Retailer_ID=?",
                       (s["retailer_id"],))
            state.update(session_id, status="DNC", outcome="DNC", cart={}, ended_at=_now())
            result.update(do_not_call_flag_updated=True,
                          next="Apologise briefly, confirm they will not be called again, and end the call. "
                               "Do not take an order.")
        else:
            # Someone other than the owner cannot opt the shop out of calls.
            result.update(do_not_call_flag_updated=False,
                          next="Request noted for the owner's review. End the call politely.")
    elif event_type == "HUMAN_ESCALATION":
        result["next"] = "Tell the retailer a sales representative will call them back. Do not obstruct."
    elif event_type == "COMPLAINT":
        result["next"] = "Acknowledge, apologise, give the reference number, say the team will follow up."
        result["reference"] = f"CMP-{event_id:05d}"
    return result


# --------------------------------------------------------------------------- tool 7 (added)
def read_back_order(session_id: str) -> dict:
    """Produce the canonical order summary that must be read to the retailer before confirming."""
    s, e = _gate(session_id)
    if e:
        return e
    if not s["cart"]:
        return _err("EMPTY_CART", "Nothing in the order yet.")
    view = cart_view(s)
    state.update(session_id, readback_version=s["cart_version"], readback_user_turn=s["user_turn"])
    parts = [f"{l['product_name']} {l['pack_size']} x {l['quantity']} {l['selling_unit']}" for l in view["lines"]]
    return {
        "ok": True,
        **view,
        "summary_text": "; ".join(parts) + f". Total billing value Rs {view['grand_total_inr']:,.0f}.",
        "next": "Read every line and the total to the retailer in their language, then ask for explicit "
                "confirmation. Only call finalize_order after they say yes in their NEXT reply.",
    }


# --------------------------------------------------------------------------- tool 8
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def finalize_order(session_id: str, explicit_confirmation: bool) -> dict:
    s, e = _gate(session_id)
    if e:
        return e
    if s["order_id"]:
        o = db.query_one("SELECT * FROM orders WHERE order_id=?", (s["order_id"],))
        return {"ok": True, "status": "ALREADY_FINALIZED", "order": _order_payload(o)}
    if explicit_confirmation is not True:
        return _err("CONFIRMATION_REQUIRED", "The retailer has not explicitly confirmed.")
    if not s["cart"]:
        return _err("EMPTY_CART", "Cannot place an empty order.")
    if s["readback_version"] != s["cart_version"]:
        return _err("READBACK_REQUIRED",
                    "The order changed after the last read-back (or was never read back). Call read_back_order, "
                    "read it to the retailer and get a fresh confirmation.")
    if s["user_turn"] <= (s["readback_user_turn"] or 0):
        return _err("AWAITING_RETAILER_CONFIRMATION",
                    "You have not heard the retailer's reply to the read-back yet. Ask and wait.")
    if s["low_confidence_turn"]:
        return _err("LOW_CONFIDENCE_TURN", "Confirmation was not heard clearly. Ask the retailer to confirm again.")

    for sku, qty in s["cart"].items():  # stock may have moved since the item was added
        available = _stock(s["distributor_id"], sku)["Available_Stock_Units"]
        if qty > available:
            return _err("INSUFFICIENT_STOCK", f"{sku}: only {available} left now.", sku_id=sku,
                        available_stock=available)

    r = _retailer(s["retailer_id"])
    view = cart_view(s)
    order_id = "ORD-" + datetime.now().strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()
    created = _now()
    with db.transaction():
        db.connect().execute(
            "INSERT INTO orders (order_id, session_id, retailer_id, distributor_id, items_json, "
            "total_billing_value_inr, total_units, confirmation_status, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (order_id, session_id, s["retailer_id"], s["distributor_id"], json.dumps(view["lines"]),
             view["grand_total_inr"], view["total_units"], "CONFIRMED", created),
        )
        if config.RESERVE_STOCK_ON_ORDER:
            for sku, qty in s["cart"].items():
                left = _stock(s["distributor_id"], sku)["Available_Stock_Units"] - qty
                db.connect().execute(
                    "UPDATE Distributor_Inventory SET Available_Stock_Units=?, Stock_Status=? "
                    "WHERE Distributor_ID=? AND SKU_ID=?",
                    (left, _stock_status(left), s["distributor_id"], sku),
                )
        db.connect().execute("UPDATE call_sessions SET order_id=?, outcome='ORDER_PLACED' WHERE session_id=?",
                             (order_id, session_id))
    o = db.query_one("SELECT * FROM orders WHERE order_id=?", (order_id,))
    return {"ok": True, "status": "CONFIRMED", "order": _order_payload(o, r["Retailer_Name"])}


def _order_payload(o: dict, retailer_name: str | None = None) -> dict:
    if retailer_name is None:
        retailer_name = _retailer(o["retailer_id"])["Retailer_Name"]
    return {
        "order_id": o["order_id"],
        "session_id": o["session_id"],
        "retailer_id": o["retailer_id"],
        "retailer_name": retailer_name,
        "distributor_id": o["distributor_id"],
        "items": json.loads(o["items_json"]),
        "total_units": o["total_units"],
        "total_billing_value_inr": o["total_billing_value_inr"],
        "currency": "INR",
        "pricing_basis": "Distributor_Billing_Price_INR",
        "confirmation_status": o["confirmation_status"],
        "channel": o["channel"],
        "created_at": o["created_at"],
    }


# --------------------------------------------------------------------------- tool 9 (added)
def end_call(session_id: str, outcome: str, summary: str = "", discard_cart: bool = False) -> dict:
    """Close the call (in Phase 3 this hangs up the phone line).

    Refuses to close while the cart holds items that were never ordered: the model must either place
    the order (finalize_order) or say so and pass discard_cart=True. This stops the agent from telling a
    retailer "your order is confirmed" when nothing was placed.
    """
    s = _session(session_id)
    if s is None:
        return _err("UNKNOWN_SESSION", "No such call session.")
    outcome = (outcome or "OTHER").upper()
    if outcome not in CALL_OUTCOMES:
        outcome = "OTHER"
    active = s["status"] == "ACTIVE"
    if active and not s["order_id"] and s["cart"] and not discard_cart:
        if s["readback_version"] == s["cart_version"] and s["user_turn"] > (s["readback_user_turn"] or 0):
            hint = ("The order was read back and the retailer has replied. If they said yes, call "
                    "finalize_order(explicit_confirmation=true) now, then end_call.")
        else:
            hint = "Call read_back_order, read it to the retailer and get their yes before finalize_order."
        return _err("ORDER_NOT_PLACED",
                    "No order has been placed, so do not tell the retailer it is confirmed. " + hint +
                    " If the retailer does not want the order, say so and call end_call with discard_cart=true.",
                    cart=cart_view(s))
    # Facts in the database win over what the model says happened.
    if s["order_id"]:
        outcome = "ORDER_PLACED"
    elif s["status"] == "DNC":
        outcome = "DNC"
    elif s["identity_verified"] == state.WRONG_PERSON:
        outcome = "WRONG_PERSON"
    elif outcome == "ORDER_PLACED":
        outcome = "OTHER"
    if s["status"] != "DNC":
        state.update(session_id, status="ENDED", outcome=outcome, ended_at=_now())
    if summary:
        state.log_turn(session_id, "system", f"CALL SUMMARY: {summary}")
    return {"ok": True, "outcome": outcome, "next": "Say a short goodbye. Do not ask further questions."}


# ----------------------------------------------------------------------------- reporting
def session_snapshot(session_id: str) -> dict:
    s = _session(session_id)
    if s is None:
        return _err("UNKNOWN_SESSION", "No such call session.")
    order = db.query_one("SELECT * FROM orders WHERE order_id=?", (s["order_id"],)) if s["order_id"] else None
    r = _retailer(s["retailer_id"])
    return {
        "session_id": session_id,
        "retailer_id": s["retailer_id"],
        "retailer": {"name": r["Retailer_Name"], "city": r["City"], "language": r["Preferred_Language"],
                     "contact_id": r["Synthetic_Contact_ID"]},
        "distributor_id": s["distributor_id"],
        "identity_verified": {1: True, 0: None, -1: False}[s["identity_verified"]],
        "readback_done": bool(s["cart"]) and s["readback_version"] == s["cart_version"],
        "status": s["status"],
        "outcome": s["outcome"],
        "cart": cart_view(s),
        "cart_version": s["cart_version"],
        "crm_events": db.query("SELECT * FROM crm_events WHERE session_id=? ORDER BY event_id", (session_id,)),
        "final_order": _order_payload(order) if order else None,
    }


def get_dnc_retailers() -> list[dict]:
    """For the console's 'show DNC' toggle: shown with a badge, never dialled."""
    rows = db.query(
        """SELECT m.Retailer_ID, m.Retailer_Name, m.City, m.Preferred_Language, p.Preferred_Calling_Window
           FROM Retailer_Master m JOIN Retailer_Preferences p USING (Retailer_ID)
           WHERE p.Do_Not_Call_Flag = 'Yes' ORDER BY m.Retailer_ID"""
    )
    return [{"retailer_id": r["Retailer_ID"], "retailer_name": r["Retailer_Name"], "city": r["City"],
             "language": r["Preferred_Language"], "calling_window": r["Preferred_Calling_Window"],
             "do_not_call": True} for r in rows]


def market_pulse() -> dict:
    """Field intelligence gathered by calls: lost sales, competitor activity, complaints, callbacks, DNC."""
    ev = db.query(
        """SELECT e.*, m.Retailer_Name, m.City, pm.Product_Name, pm.Pack_Size, pm.Distributor_Billing_Price_INR AS price
           FROM crm_events e
           JOIN Retailer_Master m ON m.Retailer_ID = e.retailer_id
           LEFT JOIN Product_Master pm ON pm.SKU_ID = e.sku_id
           ORDER BY e.event_id DESC"""
    )

    def pick(*types_):
        return [e for e in ev if e["event_type"] in types_]

    lost = []
    for e in pick("LOST_SALES_STOCKOUT"):
        short = (e["requested_qty"] - max(e["available_qty"] or 0, 0)) if e["requested_qty"] else None
        lost.append({
            "retailer": f"{e['Retailer_Name']}, {e['City']}", "sku_id": e["sku_id"],
            "product": f"{e['Product_Name']} {e['Pack_Size']}", "requested_qty": e["requested_qty"],
            "available_qty": e["available_qty"], "short_units": short,
            "lost_value_inr": round(short * e["price"], 2) if short and e["price"] else None,
            "at": e["created_at"],
        })

    def brief(rows):
        return [{"retailer": f"{e['Retailer_Name']}, {e['City']}", "type": e["event_type"], "notes": e["notes"],
                 "callback_time": e["callback_time"], "at": e["created_at"]} for e in rows]

    orders = db.query("SELECT COUNT(*) n, COALESCE(SUM(total_billing_value_inr),0) v FROM orders")[0]
    sessions = db.query("SELECT outcome, COUNT(*) n FROM call_sessions WHERE outcome IS NOT NULL GROUP BY outcome")
    return {
        "summary": {
            "calls_with_outcome": sum(r["n"] for r in sessions),
            "outcomes": {r["outcome"]: r["n"] for r in sessions},
            "orders": orders["n"],
            "order_value_inr": orders["v"],
            "lost_sales_value_inr": round(sum(x["lost_value_inr"] or 0 for x in lost), 2),
        },
        "lost_sales": lost,
        "competitor_insights": brief(pick("MARKET_INSIGHT")),
        "complaints_escalations": brief(pick("COMPLAINT", "HUMAN_ESCALATION")),
        "callbacks": brief(pick("CALLBACK_SCHEDULED")),
        "dnc_updates": brief(pick("DNC_REQUEST")),
        "discount_requests": brief(pick("DISCOUNT_INQUIRY")),
    }
