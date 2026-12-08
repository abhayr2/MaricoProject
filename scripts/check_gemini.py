"""Quick health check: is the key valid, which Gemini models answer right now, and does tool calling work?

    python scripts/check_gemini.py            # probe models, then run one short real call (CS04)
    python scripts/check_gemini.py --probe    # probe models only

Takes about a minute. Prints a recommendation for GEMINI_MODEL / GEMINI_FALLBACK_MODELS.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

from src import config  # noqa: E402

CANDIDATES = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.1-flash-lite",
              "gemini-3.7-flash"]

PING_TOOL = types.Tool(function_declarations=[types.FunctionDeclaration(
    name="update_cart", description="Add an item to the order.",
    parameters_json_schema={"type": "object", "properties": {
        "sku_id": {"type": "string"}, "quantity": {"type": "number"}}, "required": ["sku_id", "quantity"]})])


def probe(client, model: str) -> dict:
    t = time.time()
    try:
        r = client.models.generate_content(
            model=model,
            contents="Retailer says: 'Parachute 500 ml (SKU P001) ke 15 piece bhej do'. Record it.",
            config=types.GenerateContentConfig(tools=[PING_TOOL],
                                               automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)),
        )
        fcs = r.function_calls or []
        ok = bool(fcs) and fcs[0].name == "update_cart"
        detail = f"tool call {fcs[0].name}({dict(fcs[0].args)})" if fcs else f"no tool call; text: {(r.text or '')[:60]!r}"
        return {"model": model, "ok": ok, "secs": round(time.time() - t, 1), "detail": detail}
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", "")
        return {"model": model, "ok": False, "secs": round(time.time() - t, 1),
                "detail": f"{code} {type(exc).__name__}: {str(exc)[:110]}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="only probe models, skip the sample call")
    args = ap.parse_args()

    if not config.GEMINI_API_KEY:
        print("GEMINI_API_KEY is empty. Put it in .env (copy .env.example to .env).")
        return 2
    print(f"Key loaded (...{config.GEMINI_API_KEY[-4:]}). Configured model: {config.GEMINI_MODEL}; "
          f"fallbacks: {config.GEMINI_FALLBACK_MODELS}; thinking level: {config.GEMINI_THINKING_LEVEL or 'default'}\n")
    client = genai.Client(api_key=config.GEMINI_API_KEY, http_options=types.HttpOptions(timeout=25_000))

    order = list(dict.fromkeys([config.GEMINI_MODEL, *config.GEMINI_FALLBACK_MODELS, *CANDIDATES]))
    results = []
    for m in order:
        r = probe(client, m)
        results.append(r)
        print(f"  {'OK  ' if r['ok'] else 'FAIL'} {m:<24} {r['secs']:>5}s  {r['detail']}")
        if "API_KEY" in r["detail"] or "PERMISSION_DENIED" in r["detail"] or " 401 " in f" {r['detail']} ":
            print("\nThe key was rejected. Check GEMINI_API_KEY in .env.")
            return 2

    good = sorted([r for r in results if r["ok"]], key=lambda r: r["secs"])
    if not good:
        print("\nNo model answered. Check the key, your network, or try again in a few minutes.")
        return 1
    primary = good[0]["model"] if config.GEMINI_MODEL not in [g["model"] for g in good] else config.GEMINI_MODEL
    fallbacks = [g["model"] for g in good if g["model"] != primary][:2]
    print(f"\nRecommended .env:\n  GEMINI_MODEL={primary}\n  GEMINI_FALLBACK_MODELS={','.join(fallbacks)}")

    if args.probe:
        return 0

    # ---- one real conversation through the full agent, on a throwaway database
    print(f"\nRunning one real call (quantity change 10 -> 15) on {primary} ...")
    from src import db
    from src.agent import TelecallerAgent
    from src.ingest import ingest
    from tests.scenario_data import pick

    tmp = Path(tempfile.mkdtemp()) / "check.db"
    ingest(config.DATA_XLSX, tmp, verbose=False)
    db.use_database(tmp)
    agent = TelecallerAgent(model=primary)
    agent.models = [primary, *fallbacks]
    sid, greeting = agent.start_call(pick("standard")["retailer_id"])
    print(f"  AGENT   : {greeting}")
    lines = ["Haan ji, main hi maalik hoon. Boliye.", "Parachute 500 ml ke 10 piece bhej dijiye.",
             "Nahi, 10 nahi, 15 kar dijiye. Aur kuch nahi.", "Haan ji, sahi hai. Confirm kar dijiye.",
             "Haan ji, confirm.", "Dhanyavaad."]
    res = None
    for line in lines:
        t = time.time()
        res = agent.send_message(sid, line)
        tools_used = ", ".join(c["name"] + ("" if c["result"].get("ok") else f"!{c['result'].get('error')}")
                               for c in res["tool_calls_made"])
        print(f"  RETAILER: {line}")
        print(f"  AGENT   : {res['reply']}   [{time.time() - t:.1f}s; {res['model']}; tools: {tools_used or '-'}]")
        if res["call_ended"]:
            break
    order_lines = {i["sku_id"]: i["quantity"] for i in (res["final_order"] or {}).get("items", [])}
    ok = order_lines.get("P001") == 15
    print(f"\n{'PASS' if ok else 'CHECK'}: final order = {order_lines or 'none'} (expected P001 x 15)")
    print("Next: python -m tests.run_scenarios")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
