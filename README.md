# Marico AI Telecaller — Phases 1 & 2 (backend + text-mode agent)

An outbound sales agent for General Trade retailers. The **LLM handles the conversation; Python owns
every fact** — identity gating, stock checks, unit conversion, prices, totals and order creation.

```
retailer text ──► TelecallerAgent (Gemini, tool calling) ──► 8 deterministic tools ──► SQLite (marico.db)
                        ▲  reply text                                 │
                        └──────────────── Phase 3: Sarvam STT / TTS ◄─┘
```

## Run it (Windows PowerShell)

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          # then put your GEMINI_API_KEY in .env
python -m src.ingest            # builds marico.db and checks row counts
pytest -q                       # 64 tests, no API keys needed
python scripts/check_gemini.py  # ~1 min: which models answer now + one real sample call
python -m tests.run_scenarios   # all 19 Call_Scenarios against real Gemini
python scripts\check_voice.py   # free edge-tts voices for all 11 languages (+ Sarvam if keyed)
uvicorn src.api:app --port 8000 # demo console at http://localhost:8000/  (API docs at /docs)
```

Useful runner flags: `--only CS04,CS07`, `--repeat 3` (LLMs vary run to run, so check pass *rates*),
`--simulator` (Gemini plays the retailer from the scenario text instead of a script),
`--sleep 4` (free-tier rate limits). Results go to `tests/last_run_report.json`.

Re-run `python -m src.ingest` before a demo: confirmed orders reserve stock and DNC requests update flags.

## Voice + demo console (Phases 3 & 4)

Open `http://localhost:8000/` in Chrome or Edge on the same machine (the mic needs `localhost` or HTTPS).
Pick a shop, **Start call**, then click the mic to talk and click again to send (25 s max per turn).
Clicking the mic while the agent is speaking cuts it off. The text box is the fallback when the mic or
room noise is a problem, and **Simulate poor line** forces ASR confidence 0.3 to demo CS18.

* `TTS_PROVIDER=edge` (default) costs nothing; switch to `sarvam` for rehearsal and the real demo.
  If Sarvam fails mid-call the reply is spoken by edge-tts instead, and if both fail the text still shows.
* Voice calls make the agent write in native script (Devanagari, Tamil…), because Bulbul pronounces
  Indic words best that way. The opening line for each language is translated once and cached in `.cache/`.
* The voice is chosen from the script of each reply, so a switch to English is spoken in English (CS05).
* Sarvam gives no transcript confidence, only `language_probability`; `asr_confidence` is a proxy built
  from it (empty transcript = 0). Treat CS18 in voice mode as best-effort and use the toggle to demo it.
* Language routing: Bulbul v4-flash for hi/en/bn/gu/kn/mr/ta/te, Bulbul v3 for Malayalam and Odia (`od-IN`),
  edge-tts for Assamese (Bulbul has no Assamese voice). All voices are male, matching the agent's
  masculine Hindi verb forms.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/retailers?calling_window=17:00-19:00` | Dialer queue, DNC excluded, most due first |
| POST | `/start-call` `{retailer_id}` | Opens a session, returns the greeting |
| POST | `/chat` `{session_id, message, asr_confidence?}` | One retailer turn → reply, tool calls, cart, CRM events, order |
| GET | `/session/{id}` | Full state + transcript |
| POST | `/voice/start-call` `{retailer_id}` | Voice call: greeting text + base64 audio |
| POST | `/voice/turn` (multipart: `session_id`, `audio` or `text_override`, `simulate_poor_line`) | STT → agent → TTS |
| POST | `/end-call` `{session_id}` | Hang up from the console |
| GET | `/market-pulse` | Lost sales, competitor activity, complaints, callbacks, DNC |
| GET | `/orders`, `/crm-events` | Structured outputs for the distributor OMS / CRM |

## Business logic (Deliverable C)

**When to call** (`get_callable_retailers`). Exclude Do-Not-Call retailers and anyone who ordered today.
For each retailer, `due_ratio = days since their most recent order ÷ their usual order cycle
(Purchase_Frequency_Days)`. A SKU is *likely running low* when `days since last order ≥ last order qty ÷
(avg monthly qty ÷ 30)`, i.e. the last order should be used up. Sort by `due_ratio`, then by the value of
refills the distributor can actually supply. Filter by the retailer's preferred calling window.

**What to recommend.** SKUs likely running low that the mapped distributor has in stock, highest monthly
value first. Out-of-stock SKUs are listed separately so they are never pitched.

**How much.** `suggested_qty = avg monthly qty × order cycle ÷ 30` (enough to last until the next usual
order), capped at distributor stock. The agent anchors on last time's quantity and lets the retailer decide.

**When to cross-sell.** Only if `Cross_Sell_Opportunity` is not "No clear opportunity", only one item, only
after the main order is captured, only if in stock. The label is resolved against purchase history:
a *trade-up* (200 ml → 500 ml, pitched on margin per piece) only for retailers who buy 200 ml; a
*replenishment* label tops up the pack they already buy; a *cross-sell* label introduces an item they
don't stock yet, as a ~₹500 trial.

**When to escalate.** Retailer asks for a person; a complaint about a past order; anything the agent has
no data for (delivery dates, credit, returns, schemes); discount requests (logged, not granted).

## Guarantees enforced in code (not just in the prompt)

| Rule | Where |
|---|---|
| DNC retailers can't be dialled; mid-call "don't call" flips the flag and closes the call | `open_session`, `log_crm_event` |
| No account data before the person confirms they're the owner; a non-owner can't opt the shop out | `_gate`, `verify_retailer` |
| Model never sees `session_id`; it can't touch another call | `agent.run_tool` |
| Totals use `Distributor_Billing_Price_INR` only | `cart_view` |
| Quantity can never exceed the mapped distributor's stock (also re-checked at finalise); stock-outs logged as lost sales | `update_cart`, `finalize_order` |
| "box / peti / case" rejected (no conversion in data); "dozen" and litres converted exactly | `_to_selling_units` |
| `set` replaces, `add` increments | `update_cart` |
| Order can be placed only after a read-back of the *current* cart **and** a later retailer reply | `read_back_order`, `finalize_order` |
| Low-confidence speech turns can't change the order | `begin_user_turn`, `update_cart` |
| Call outcome comes from the database, not from what the model claims | `end_call` |
