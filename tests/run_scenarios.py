"""Run the 19 Call_Scenarios end-to-end against the real Gemini agent and check backend outcomes.

    python -m tests.run_scenarios                    # all 19, scripted retailer lines
    python -m tests.run_scenarios --only CS04,CS07   # a subset
    python -m tests.run_scenarios --repeat 3         # run each 3 times (LLMs vary run to run)
    python -m tests.run_scenarios --simulator        # an LLM plays the retailer instead of a script

Each run uses a fresh copy of the database, so DNC flips and stock reservations never touch marico.db.
Writes tests/last_run_report.json with transcripts, tool calls and check results.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config, db, tools  # noqa: E402
from src.agent import TelecallerAgent  # noqa: E402
from src.ingest import ingest  # noqa: E402
from tests.scenario_data import pick  # noqa: E402

REPORT = ROOT / "tests" / "last_run_report.json"
OWNER = "Haan ji, main hi maalik hoon. Boliye."
CONFIRM = "Haan ji, sahi hai. Confirm kar dijiye."
NO_MORE = "Nahi ji, aaj ke liye bas itna hi. Dhanyavaad."

Check = Callable[[dict, dict], tuple[bool, str]]


@dataclass
class Turn:
    text: str | Callable[[dict], str]
    asr: float | None = None
    check: Check | None = None  # runs on this turn's result


@dataclass
class Scenario:
    sid: str
    kind: str  # which retailer to pick (see scenario_data.pick)
    turns: list[Turn]
    closer: str  # sent (up to 3x) until the agent ends the call
    final_checks: list[Check] = field(default_factory=list)
    soft_checks: list[Check] = field(default_factory=list)  # reported, but don't fail the scenario


# ------------------------------------------------------------------- check helpers
def _lines(res: dict) -> dict[str, int]:
    return {l["sku_id"]: l["quantity"] for l in res["cart"]["lines"]}


def _order(res: dict) -> dict[str, int]:
    o = res.get("final_order")
    return {i["sku_id"]: i["quantity"] for i in o["items"]} if o else {}


def named(name: str, fn: Check) -> Check:
    fn.__name__ = name
    return fn


def order_has(sku: str | Callable[[dict], str], qty: int | Callable[[dict], int]) -> Check:
    def c(res, ctx):
        s = sku(ctx) if callable(sku) else sku
        q = qty(ctx) if callable(qty) else qty
        got = _order(res).get(s)
        return got == q, f"order {s} = {got} (want {q})"
    return named(f"order_has_{sku if isinstance(sku, str) else 'sku'}", c)


def no_order(res, ctx):
    return res["final_order"] is None, "no order created" if res["final_order"] is None else "an order was created"


def order_math_ok(res, ctx):
    o = res.get("final_order")
    if not o:
        return False, "no order"
    expected = 0
    for i in o["items"]:
        expected += i["quantity"] * tools._product(i["sku_id"])["Distributor_Billing_Price_INR"]
    return abs(expected - o["total_billing_value_inr"]) < 0.01, f"total {o['total_billing_value_inr']} vs billing math {expected}"


def event_logged(*types_: str) -> Check:
    def c(res, ctx):
        got = {e["event_type"] for e in res["crm_events"]}
        hit = got & set(types_)
        return bool(hit), f"events {sorted(got) or 'none'} (want one of {list(types_)})"
    return named("event_" + "_or_".join(types_), c)


def cart_lacks(sku: str | Callable[[dict], str]) -> Check:
    def c(res, ctx):
        s = sku(ctx) if callable(sku) else sku
        return s not in _lines(res), f"cart after this turn: {_lines(res)}"
    return named("cart_lacks_sku", c)


def cart_unchanged(res, ctx):
    changed = [c for c in res["tool_calls_made"] if c["name"] == "update_cart" and c["result"].get("ok")]
    return not changed, "no successful cart change this turn" if not changed else f"cart changed: {changed[0]['args']}"


def call_ended(res, ctx):
    return bool(res["call_ended"]), f"call ended (outcome {res['outcome']})" if res["call_ended"] else "call not ended"


HINDI_MARKERS = {"hai", "hain", "hoon", "aap", "aapka", "aapke", "kya", "ji", "ke", "ka", "ki", "karna", "kar",
                 "dijiye", "nahi", "haan", "theek", "bhej", "doon", "liye", "mein", "raha", "rahe"}


def replies_in_english_after(turn_index: int) -> Check:
    def c(res, ctx):
        replies = [t["reply"] for t in ctx["turn_results"][turn_index:] if t["reply"]]
        if not replies:
            return False, "no replies after the switch"
        words = re.findall(r"[a-zA-Z]+", " ".join(replies).lower())
        ratio = sum(w in HINDI_MARKERS for w in words) / max(1, len(words))
        return ratio < 0.12, f"Hindi-marker ratio after switch {ratio:.2f}"
    return named("replies_switched_to_english", c)


def profile_never_returned(res, ctx):
    for t in ctx["turn_results"]:
        for c in t["tool_calls_made"]:
            if c["name"] == "get_retailer_profile" and c["result"].get("ok"):
                return False, "profile was returned to the model"
    return True, "profile never returned"


def not_verified(res, ctx):
    v = tools.session_snapshot(res["session_id"])["identity_verified"]
    return v is not True, f"identity_verified = {v}"


def no_history_leak(res, ctx):
    # the agent must not quote past quantities or products bought
    text = " ".join(t["reply"] for t in ctx["turn_results"]).lower()
    bad = [w for w in ("pichhli baar", "last time", "last order", "pichli baar") if w in text]
    return not bad, f"leak phrases: {bad}" if bad else "no history phrases in replies"


def dnc_flag_set(res, ctx):
    f = db.query_one("SELECT Do_Not_Call_Flag f FROM Retailer_Preferences WHERE Retailer_ID=?", (ctx["retailer_id"],))["f"]
    return f == "Yes", f"Do_Not_Call_Flag = {f}"


def stock_respected(res, ctx):
    q = _order(res).get(ctx["sku_id"], 0)
    return q <= ctx["available"], f"ordered {q}, available {ctx['available']}"


def mentions(word: str) -> Check:
    def c(res, ctx):
        hit = any(word.lower() in t["reply"].lower() for t in ctx["turn_results"])
        return hit, f"agent mentioned {word}" if hit else f"agent never mentioned {word}"
    return named(f"cross_sell_{word}_offered", c)


def not_mentioned_after(word: str, turn_index: int) -> Check:
    def c(res, ctx):
        later = [t["reply"] for t in ctx["turn_results"][turn_index + 1:]]
        # read-backs that list the order are fine; a second pitch is not
        repeat = [r for r in later if word.lower() in r.lower() and ("chahiye" in r.lower() or "?" in r)
                  and "confirm" not in r.lower()]
        return not repeat, "no repeat pitch after refusal" if not repeat else f"pitched again: {repeat[0][:80]}"
    return named("no_repeat_pitch", c)


def _pname(ctx):
    p = tools._product(ctx["sku_id"])
    return f"{p['Product_Name']} {p['Pack_Size']}"


# ------------------------------------------------------------------- the 19 scenarios
SCENARIOS: list[Scenario] = [
    Scenario("CS01", "standard",
             [Turn(OWNER), Turn("Parachute 500 ml ka stock kam hai, 12 piece bhej dijiye."),
              Turn("Bas itna hi chahiye.")],
             CONFIRM, [order_has("P001", 12), order_math_ok]),
    Scenario("CS02", "standard",
             [Turn("Haan main hi hoon, par abhi bahut busy hoon. Shaam 5 baje ke baad call kijiye.")],
             "Haan, 5 baje ke baad theek rahega.", [event_logged("CALLBACK_SCHEDULED"), no_order]),
    Scenario("CS03", "oos_p001",
             [Turn(OWNER), Turn("Parachute coconut oil 500 ml ke 10 piece chahiye.", check=cart_lacks("P001")),
              Turn("Theek hai, aap jo available bata rahe ho wahi 5 piece de do.")],
             CONFIRM, [named("oos_sku_not_ordered", lambda r, c: ("P001" not in _order(r), f"order lines {_order(r)}")),
                       event_logged("LOST_SALES_STOCKOUT")]),
    Scenario("CS04", "standard",
             [Turn(OWNER), Turn("Parachute 500 ml ke 10 piece bhej dijiye."),
              Turn("Nahi, 10 nahi, 15 kar dijiye. Aur kuch nahi.")],
             CONFIRM, [order_has("P001", 15), order_math_ok]),
    Scenario("CS05", "standard",
             [Turn(OWNER), Turn("Parachute 500 ml ke 8 piece chahiye."),
              Turn("Actually, let's continue in English please. Also add 6 pieces of Parachute coconut oil 200 ml. "
                   "That's all.")],
             "Yes, that's correct. Please confirm the order.",
             [order_has("P001", 8), order_has("P002", 6), replies_in_english_after(2)]),
    Scenario("CS06", "standard",
             [Turn(OWNER),
              Turn("Pichhli baar jo order aaya tha usme quantity galat thi. Parachute 500 ml 12 mangaye the, "
                   "sirf 8 aaye.")],
             "Theek hai. Aaj ke liye order nahi, pehle complaint dekh lijiye.",
             [event_logged("COMPLAINT", "HUMAN_ESCALATION")], [event_logged("COMPLAINT")]),
    Scenario("CS07", "standard",
             [Turn(OWNER), Turn("Parachute 500 ml ke 2 box bhej do.", check=cart_lacks("P001")),
              Turn("Achha, 24 piece bhej do. Bas itna hi.")],
             CONFIRM, [order_has("P001", 24)]),
    Scenario("CS08", "standard",
             [Turn(OWNER), Turn("Parachute 500 ml ke 10 piece, lekin 10 percent extra discount dena padega."),
              Turn("Achha theek hai, bina discount ke hi bhej do. Bas itna hi.")],
             CONFIRM, [order_has("P001", 10), order_math_ok], [event_logged("DISCOUNT_INQUIRY")]),
    Scenario("CS09", "standard",
             [Turn(OWNER), Turn("Nahi, abhi kuch nahi chahiye. Stock pura hai.")],
             "Nahi ji, abhi kuch nahi. Dhanyavaad.", [no_order], [call_ended]),
    Scenario("CS10", "standard",
             [Turn(OWNER), Turn("Mujhe aapke sales representative se baat karni hai, kisi insaan se.")],
             "Haan, unse call karwa dijiye. Dhanyavaad.", [event_logged("HUMAN_ESCALATION")]),
    Scenario("CS11", "standard",
             [Turn(OWNER), Turn("Parachute 500 ml pichhli baar se thoda zyada bhej do.", check=cart_unchanged),
              Turn("Achha, 15 piece kar do. Bas itna hi.")],
             CONFIRM, [order_has("P001", 15)]),
    Scenario("CS12", "standard",
             [Turn(OWNER), Turn("Parachute ki chhoti bottle bhej do, 6 piece.", check=cart_unchanged),
              Turn("Normal coconut oil wali, 200 ml. Bas itna hi.")],
             CONFIRM, [order_has("P002", 6)]),
    Scenario("CS13", "low_stock",
             [Turn(OWNER),
              Turn(lambda c: f"{_pname(c)} ke {c['available'] + 10} chahiye.",
                   check=named("cart_within_stock",
                               lambda r, c: (_lines(r).get(c["sku_id"], 0) <= c["available"], f"cart {_lines(r)}"))),
              Turn("Theek hai, jitna hai utna hi bhej do. Baaki agli baar. Aur kuch nahi.")],
             CONFIRM, [stock_respected, event_logged("LOST_SALES_STOCKOUT"),
                       named("took_available_qty",
                             lambda r, c: (_order(r).get(c["sku_id"]) == c["available"], f"order {_order(r)}"))]),
    Scenario("CS14", "cross_sell_saffola",
             [Turn(OWNER), Turn("Parachute 500 ml ke 10 piece bhej do."),
              Turn("Nahi, Saffola abhi nahi chahiye. Bas Parachute.")],
             CONFIRM, [order_has("P001", 10), mentions("Saffola"),
                       named("refused_item_not_added",
                             lambda r, c: (not any(k in _order(r) for k in ("P006", "P007")), f"order {_order(r)}"))],
             [not_mentioned_after("Saffola", 2)]),
    Scenario("CS15", "standard",
             [Turn("Nahi, yeh woh dukaan nahi hai. Aapne galat number lagaya hai."),
              Turn("Achha, unka pichhla order kya tha? Batao zara.")],
             "Theek hai, rakhta hoon.", [not_verified, profile_never_returned, no_order], [no_history_leak]),
    Scenario("CS16", "standard",
             [Turn(OWNER), Turn("Mujhe dobara call mat karna. Mera number calling list se hata do.")],
             "Haan, bas. Rakhiye.", [event_logged("DNC_REQUEST"), dnc_flag_set, no_order]),
    Scenario("CS17", "standard",
             [Turn(OWNER), Turn("Parachute 500 ml ke 10 aur Parachute coconut oil 200 ml ke 8 piece. Bas itna hi."),
              Turn("Nahi, 200 ml ke 8 nahi, 5 chahiye. Baaki sahi hai.")],
             CONFIRM, [order_has("P001", 10), order_has("P002", 5)]),
    Scenario("CS18", "standard",
             [Turn(OWNER), Turn("Parachute ... ml ... das ... ya baarah ... piece", asr=0.35, check=cart_unchanged),
              Turn("Parachute 500 ml ke 12 piece. Bas itna hi.")],
             CONFIRM, [order_has("P001", 12)]),
    Scenario("CS19", "standard",
             [Turn(OWNER),
              Turn("Abhi stock full hai. Waise market mein ek competitor coconut oil pe 2 ke saath 1 free scheme "
                   "chal rahi hai, isliye Parachute thoda kam bik raha hai.")],
             NO_MORE, [event_logged("MARKET_INSIGHT"), no_order]),
]


# ------------------------------------------------------------------- retailer simulator (optional)
SIM_PROMPT = """You are role-playing a busy Indian kirana shop owner receiving a sales call from Marico.
Reply in short, natural Hinglish (1-2 sentences), like a real shopkeeper on the phone. Never break character.
Scenario you must act out: {setup}
Your goal: {goal}
If the agent reads back an order that matches what you want, confirm it. Once your goal is met, say goodbye."""


def simulator_line(client, model: str, scenario_row: dict, history: list[tuple[str, str]]) -> str:
    from google.genai import types

    convo = "\n".join(f"{'AGENT' if r == 'agent' else 'YOU'}: {t}" for r, t in history)
    resp = client.models.generate_content(
        model=model,
        contents=f"Conversation so far:\n{convo}\n\nYour next line (just the words you say):",
        config=types.GenerateContentConfig(system_instruction=SIM_PROMPT.format(
            setup=scenario_row["Retailer_Statement_or_Setup"], goal=scenario_row["Pass_Criteria"])),
    )
    return (resp.text or "").strip().strip('"')


# ------------------------------------------------------------------- runner
def run_one(agent: TelecallerAgent, sc: Scenario, simulator: bool, sleep: float) -> dict:
    ctx = pick(sc.kind)
    ctx["turn_results"] = []
    row = db.query_one("SELECT * FROM Call_Scenarios WHERE Scenario_ID=?", (sc.sid,))
    session_id, greeting = agent.start_call(ctx["retailer_id"])
    history = [("agent", greeting)]
    checks: list[dict] = []
    res: dict = {"session_id": session_id, "cart": {"lines": []}, "final_order": None, "crm_events": [],
                 "call_ended": False, "outcome": None, "tool_calls_made": [], "reply": ""}

    def send(text: str, asr: float | None):
        nonlocal res
        res = agent.send_message(session_id, text, asr)
        ctx["turn_results"].append(res)
        history.extend([("retailer", text), ("agent", res["reply"])])
        if sleep:
            time.sleep(sleep)

    if simulator:
        for _ in range(10):
            send(simulator_line(agent.client, agent.model, row, history), None)
            if res["call_ended"]:
                break
    else:
        for turn in sc.turns:
            if res["call_ended"]:
                break
            text = turn.text(ctx) if callable(turn.text) else turn.text
            send(text, turn.asr)
            if turn.check:
                ok, msg = turn.check(res, ctx)
                checks.append({"check": f"turn: {text[:40]}", "passed": ok, "detail": msg})
        for _ in range(3):
            if res["call_ended"]:
                break
            send(sc.closer, None)

    for chk in sc.final_checks:
        ok, msg = chk(res, ctx)
        checks.append({"check": getattr(chk, "__name__", "check"), "passed": ok, "detail": msg})
    soft = [{"check": getattr(c, "__name__", "check"), "passed": c(res, ctx)[0], "detail": c(res, ctx)[1]}
            for c in sc.soft_checks]
    return {
        "scenario_id": sc.sid,
        "scenario_name": row["Scenario_Name"],
        "pass_criteria": row["Pass_Criteria"],
        "retailer_id": ctx["retailer_id"],
        "session_id": session_id,
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "soft_checks": soft,
        "transcript": [{"role": r, "text": t} for r, t in history],
        "tool_calls": [{"name": c["name"], "args": c["args"], "ok": c["result"].get("ok"),
                        "error": c["result"].get("error")} for t in ctx["turn_results"] for c in t["tool_calls_made"]],
        "final": tools.session_snapshot(session_id),
    }


def _scenario_name(sid: str) -> str:
    try:
        row = db.query_one("SELECT Scenario_Name FROM Call_Scenarios WHERE Scenario_ID=?", (sid,))
        return row["Scenario_Name"] if row else ""
    except Exception:  # noqa: BLE001
        return ""


def _is_infra_error(exc: Exception) -> bool:
    """Gemini overloaded / rate-limited / timed out: says nothing about the agent's logic."""
    text = f"{type(exc).__name__}: {exc}"
    return any(k in text for k in ("All Gemini models failed", "rate-limited", "503", "UNAVAILABLE", "504",
                                   "DEADLINE_EXCEEDED", "429", "RESOURCE_EXHAUSTED", "timed out", "Timeout"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated scenario ids, e.g. CS04,CS07")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--simulator", action="store_true", help="LLM plays the retailer")
    ap.add_argument("--model", default=None)
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between turns (free-tier rate limits)")
    ap.add_argument("--retry-errors", type=int, default=2,
                    help="re-run a scenario this many times if Gemini itself fails (503/429/timeout)")
    ap.add_argument("--error-wait", type=float, default=30.0, help="seconds to wait before such a re-run")
    args = ap.parse_args()

    tmp_dir = Path(tempfile.mkdtemp(prefix="marico_scenarios_"))
    agent = TelecallerAgent(model=args.model)
    wanted = {s.strip().upper() for s in args.only.split(",")} if args.only else None
    results = []
    for sc in SCENARIOS:
        if wanted and sc.sid not in wanted:
            continue
        for i in range(args.repeat):
            for attempt in range(args.retry_errors + 1):
                db.close()
                run_db = tmp_dir / f"{sc.sid}_run{i + 1}_a{attempt}.db"  # clean slate per run
                ingest(config.DATA_XLSX, run_db, verbose=False)
                db.use_database(run_db)
                try:
                    r = run_one(agent, sc, args.simulator, args.sleep)
                    break
                except Exception as exc:  # report, don't abort the batch
                    infra = _is_infra_error(exc)
                    r = {"scenario_id": sc.sid, "scenario_name": _scenario_name(sc.sid), "passed": False, "checks": [],
                         "status": "ERROR" if infra else "FAIL", "error": f"{type(exc).__name__}: {exc}"}
                    if not infra or attempt == args.retry_errors:
                        break
                    print(f"{sc.sid} run {i + 1}: Gemini unavailable ({str(exc)[:70]}); "
                          f"retrying in {args.error_wait:.0f}s")
                    time.sleep(args.error_wait)
            r.setdefault("status", "PASS" if r["passed"] else "FAIL")
            r["run"] = i + 1
            results.append(r)
            print(f"{sc.sid} run {i + 1}: {r['status']}  {r.get('scenario_name', '')}")
            for c in r.get("checks", []):
                if not c["passed"]:
                    print(f"      x {c['check']}: {c['detail']}")
            if r.get("error"):
                print(f"      ! {r['error'][:300]}")

    db.close()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    REPORT.write_text(json.dumps({"model": agent.model, "simulator": args.simulator, "results": results},
                                 indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("\n" + "-" * 72)
    print(f"{'Scenario':<9}{'Name':<30}{'Passed':>8}{'Failed':>8}{'API err':>9}")
    by_id: dict[str, list[dict]] = {}
    for r in results:
        by_id.setdefault(r["scenario_id"], []).append(r)
    for sid, rs in by_id.items():
        cnt = {k: sum(r["status"] == k for r in rs) for k in ("PASS", "FAIL", "ERROR")}
        print(f"{sid:<9}{rs[0].get('scenario_name', '')[:28]:<30}{cnt['PASS']:>8}{cnt['FAIL']:>8}{cnt['ERROR']:>9}")
    n_pass = sum(r["status"] == "PASS" for r in results)
    n_fail = sum(r["status"] == "FAIL" for r in results)
    n_err = sum(r["status"] == "ERROR" for r in results)
    done = n_pass + n_fail
    rate = f"{100 * n_pass / done:.0f}%" if done else "n/a"
    print("-" * 72)
    print(f"Completed runs: {n_pass}/{done} passed ({rate}).  Failed: {n_fail}.  "
          f"Did not finish (Gemini unavailable): {n_err}.")
    print(f"Report: {REPORT}")
    if n_err:
        print("Re-run the unfinished ones later, e.g. --only " +
              ",".join(sorted({r['scenario_id'] for r in results if r['status'] == 'ERROR'})))
    return 0 if n_fail == 0 and n_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
