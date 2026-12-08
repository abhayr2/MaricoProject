# Marico AI Telecalling Agent — Build Specification (Phases 1 & 2)

## 1. Objective & Scope
Build the **core deterministic backend, LLM tool-calling agent (text mode), and automated test harness** for Marico's AI-Powered General Trade Telecalling Agent.

**Strict Scope for This Phase:**
- **IN SCOPE:**
  1. Ingest `Marico_Synthetic_Data.xlsx` (all 6 data sheets) into a local SQLite database (`marico.db`).
  2. Build a Python + FastAPI backend with deterministic state management, cart math, stock validation, privacy gating, and CRM/order logging.
  3. Wire a text-mode conversational agent loop using **Gemini API** (`google-genai` SDK, e.g., `gemini-2.5-flash` or configurable model via `.env`) with strict function/tool calling.
  4. Build an automated text-mode test harness that runs and validates all **19 scenarios** from the `Call_Scenarios` sheet against their `Pass_Criteria`.
- **OUT OF SCOPE (Next Phase):**
  - Do **not** integrate Sarvam STT/TTS, audio streaming, or the React frontend yet. Keep the agent interface cleanly decoupled (`process_user_turn(session_id, user_text) -> agent_reply_text`) so Sarvam STT/TTS can be plugged in seamlessly in Phase 3.

---

## 2. Project Structure
Create the following clean modular layout:

```text
marico-telecaller/
├── .env.example                 # GEMINI_API_KEY, GEMINI_MODEL
├── requirements.txt             # fastapi, uvicorn, pandas, openpyxl, pydantic, google-genai, pytest
├── data/
│   └── Marico_Synthetic_Data.xlsx
├── src/
│   ├── __init__.py
│   ├── ingest.py                # Excel -> SQLite (marico.db) loader
│   ├── db.py                    # SQLite connection & query helpers
│   ├── models.py                # Pydantic schemas for cart, orders, CRM events, tool I/O
│   ├── tools.py                 # The 7 deterministic backend tool functions
│   ├── state.py                 # In-memory/SQLite session state (identity_verified, cart, logs)
│   ├── prompt.py                # System prompt & dynamic per-call context builder
│   ├── agent.py                 # Gemini tool-calling conversation loop
│   └── api.py                   # FastAPI endpoints (for later UI + Sarvam voice hookup)
└── tests/
    └── run_scenarios.py         # Automated test runner for Call_Scenarios (CS01–CS19)
```

---

## 3. Critical Dataset Traps & Business Rules (MUST ENFORCE)

These are exact edge cases present in `Marico_Synthetic_Data.xlsx` and the evaluation rubric. **Never leave math, stock checks, or privacy rules to the LLM—enforce them in Python.**

1. **The `R001` Do-Not-Call (DNC) Trap:**
   - Row 1 (`R001` – Sharma Traders) has `Do_Not_Call_Flag = Yes` (one of 3 DNC retailers in the dataset).
   - The dialer/queue logic **must filter out** `Do_Not_Call_Flag == 'Yes'` from outbound calling.
   - If a retailer requests DNC mid-call (`CS16`), immediately log a `DNC_REQUEST` event, update `Do_Not_Call_Flag = 'Yes'` in SQLite, and end the call politely without creating an order.

2. **Identity Verification Privacy Gate (`CS15`):**
   - When an outbound call starts, the agent must **only** state its name (Marico AI representative) and ask if it is speaking with the retailer/owner.
   - **Hard Backend Gate:** `get_retailer_profile()` must return an error (`"IDENTITY_NOT_VERIFIED"`) until `verify_retailer(session_id, confirmed=True)` has been called. Never leak purchase history, past orders, or balances to an unverified person.

3. **Pricing Rule — Billing Price vs. MRP:**
   - Always calculate line totals and order grand totals in Python using `Distributor_Billing_Price_INR`.
   - **Never** use `MRP_INR` for order value calculations.
   - *Differentiator:* You may compute retailer margin (`MRP_INR - Distributor_Billing_Price_INR`) and expose it in `get_retailer_profile()` / `search_sku_and_stock()` so the agent can pitch trade-ups in terms of rupee profit per unit.

4. **Strict Inventory Cap (`CS03`, `CS13`):**
   - Always look up stock using the retailer's mapped `Distributor_ID` from `Retailer_Master` joined with `Distributor_Inventory`.
   - `update_cart()` **must reject** any quantity exceeding `Available_Stock_Units`. Return the exact `Available_Stock_Units` and suggest 1 in-stock alternative SKU from the same brand/category.
   - Also log a `LOST_SALES_STOCKOUT` market-pulse record whenever requested quantity exceeds available stock.

5. **Pack-Size & Unit Ambiguity (`CS07`, `CS11`, `CS12`):**
   - `Product_Master` contains both `P006` (*Saffola Gold 1 litre*) and `P007` (*Saffola Gold 5 litre*). If a retailer says *"10 litres of Saffola Gold"* or *"Parachute small bottle"*, `search_sku_and_stock()` must return **all matching candidate SKUs** so the agent asks a clarifying question instead of guessing.
   - **Colloquial units (`CS07`):** If a retailer asks for *"10 boxes"*, *"2 peti"*, or *"a few more"* (`CS11`), the agent must **not** invent a conversion factor (e.g., do not assume 1 box = 12 pieces). It must ask the retailer to confirm the exact quantity in the SKU's `Selling_Unit` (pieces/packs/bottles).

6. **Mid-Call Order Edits (`CS04`, `CS17`):**
   - `update_cart()` must explicitly distinguish between:
     - `action="add"` (adds to cart or increments if explicitly requested)
     - `action="set"` / `action="update"` (overwrites existing quantity—e.g., changing 10 to 15 results in **15**, never 25)
     - `action="remove"` (removes SKU from cart)
   - After any modification, the agent must read back the updated full cart before calling `finalize_order()`.

7. **Explicit Order Confirmation Gate:**
   - `finalize_order(session_id, explicit_confirmation=True)` must fail if the cart is empty or `explicit_confirmation` is False.
   - The agent must read back every SKU, pack size, quantity, and total billing value, and receive explicit verbal/text confirmation before finalizing.

8. **Cross-Sell Discipline (`CS14`):**
   - Read `Cross_Sell_Opportunity` from `Retailer_Preferences`.
   - If `Cross_Sell_Opportunity` is `"No clear opportunity"` (23 retailers in the sheet), **do not pitch a cross-sell**.
   - Otherwise, pitch **at most one** relevant, in-stock cross-sell/upsell item *only after* the primary replenishment requirement is captured.

9. **Unauthorized Discounts, Complaints & Market Intelligence (`CS06`, `CS08`, `CS10`, `CS19`):**
   - **Discounts (`CS08`):** Never promise unauthorized discounts or schemes. State that billing prices follow standard distributor terms and offer to log a sales-rep callback.
   - **Complaints / Escalations (`CS06`, `CS10`):** Acknowledge empathetically, do not argue, log a structured CRM ticket via `log_crm_event()`, and escalate to a human representative.
   - **Competitor Promos (`CS19`):** Capture competitor brand/offer details via `log_crm_event(event_type="MARKET_INSIGHT", ...)` without forcing an order.

10. **Multilingual & Code-Switching Readiness (`CS05`):**
    - `Retailer_Master` spans **10 regional languages** (Hindi, Tamil, Gujarati, Marathi, Telugu, Kannada, Malayalam, Bengali, Odia, Assamese).
    - Start in the retailer's `Preferred_Language` (or Hinglish/Romanized script in text mode if preferred), and immediately mirror the user's language if they switch mid-call (e.g., Hindi to English).

---

## 4. Phase 1: Database Ingestion & Deterministic Backend

### A. `src/ingest.py`
Read `data/Marico_Synthetic_Data.xlsx` using `pandas` + `openpyxl` and load these 6 sheets into `marico.db`:
- `Retailer_Master`
- `Product_Master`
- `Purchase_History`
- `Distributor_Inventory`
- `Retailer_Preferences`
- `Call_Scenarios`

Also create 3 runtime tables in `marico.db`:
- `orders` (`order_id`, `session_id`, `retailer_id`, `distributor_id`, `items_json`, `total_billing_value_inr`, `confirmation_status`, `created_at`)
- `crm_events` (`event_id`, `session_id`, `retailer_id`, `event_type`, `notes`, `callback_time`, `created_at`)
  - Supported `event_type` values: `CALLBACK_SCHEDULED`, `COMPLAINT`, `HUMAN_ESCALATION`, `DNC_REQUEST`, `MARKET_INSIGHT`, `DISCOUNT_INQUIRY`, `LOST_SALES_STOCKOUT`
- `call_sessions` (`session_id`, `retailer_id`, `identity_verified`, `cart_json`, `status`, `created_at`)

### B. `src/tools.py` — The 7 Backend Tools
Expose these exact deterministic Python functions (and register them as Gemini tool declarations):

1. `get_callable_retailers(calling_window: str | None = None, limit: int = 20) -> list[dict]`
   - Excludes `Do_Not_Call_Flag == 'Yes'`.
   - Calculates `urgency_score = avg(Days_Since_Last_Order) / Purchase_Frequency_Days` (handle nulls/zeros safely).
   - Filters by `Preferred_Calling_Window` if provided, sorted by `urgency_score` descending.

2. `verify_retailer(session_id: str, confirmed: bool) -> dict`
   - Sets `identity_verified = confirmed` in session state.
   - If `confirmed` is False, marks session as `WRONG_PERSON` and instructs agent to apologize and end the call without sharing any account data.

3. `get_retailer_profile(session_id: str) -> dict`
   - **Hard Gate:** Raises/returns `{"error": "IDENTITY_NOT_VERIFIED"}` if `identity_verified` is not True.
   - Returns: retailer name, city, `Preferred_Language`, `Distributor_ID`, top overdue/recent SKUs from `Purchase_History` (with last qty & days since last order), and `Cross_Sell_Opportunity` (or `None` if `"No clear opportunity"`).

4. `search_sku_and_stock(session_id: str, query: str) -> dict`
   - Matches `query` against `Product_Master` (`Brand`, `Product_Name`, `Pack_Size`, `Category`, `SKU_ID`).
   - Joins with `Distributor_Inventory` for the session's `Distributor_ID`.
   - Returns matching SKUs with `SKU_ID`, `Product_Name`, `Pack_Size`, `Selling_Unit`, `Distributor_Billing_Price_INR`, `MRP_INR`, `Retailer_Margin_INR`, `Available_Stock_Units`, and `Stock_Status`.
   - Includes a boolean `is_ambiguous: True` if multiple pack sizes/SKUs match.

5. `update_cart(session_id: str, action: Literal["add", "set", "remove"], sku_id: str, quantity: int = 0) -> dict`
   - Validates `sku_id` exists and `quantity` is a positive integer for `add`/`set`.
   - Checks `Available_Stock_Units` for the retailer's `Distributor_ID`.
   - If requested quantity > `Available_Stock_Units`:
     - Rejects the update (`status: "INSUFFICIENT_STOCK"`).
     - Logs a `LOST_SALES_STOCKOUT` event in `crm_events`.
     - Returns `available_stock` and up to 2 in-stock alternative SKUs from the same brand/category.
   - Otherwise updates session cart, recalculates all line totals and `grand_total_inr` using `Distributor_Billing_Price_INR`, and returns the full updated cart.

6. `log_crm_event(session_id: str, event_type: str, notes: str, callback_time: str | None = None) -> dict`
   - Inserts a structured record into `crm_events`.
   - If `event_type == "DNC_REQUEST"`, also updates `Retailer_Preferences.Do_Not_Call_Flag = 'Yes'` in `marico.db`.

7. `finalize_order(session_id: str, explicit_confirmation: bool) -> dict`
   - Rejects if `explicit_confirmation` is not True or cart is empty.
   - Writes structured order record to `orders` table and returns the final JSON payload (`order_id`, `retailer_id`, `distributor_id`, `items`, `total_billing_value_inr`, `confirmation_status: "CONFIRMED"`).

---

## 5. Phase 2: Text-Mode Agent & Automated 19-Scenario Test Harness

### A. `src/agent.py` & `src/prompt.py`
- Build a `TelecallerAgent` class using `google-genai` with automatic/manual tool-calling loop.
- Keep conversation history per `session_id`.
- Expose `start_call(retailer_id: str) -> tuple[str, str]` (returns `session_id` and the agent's opening greeting—strictly without revealing purchase history) and `send_message(session_id: str, user_text: str) -> dict` (returns `reply`, `tool_calls_made`, `cart`, `crm_events`, `final_order`).
- **System Prompt Rules:**
  - Sound like a warm, concise, respectful Indian FMCG sales rep—not a robotic IVR.
  - Keep responses short (2–3 sentences max per turn) because this will be spoken aloud in Phase 3.
  - Strictly obey all 10 business rules in Section 3.

### B. `tests/run_scenarios.py`
Build an automated test script that reads all 19 rows from `Call_Scenarios` (`CS01`–`CS19`) in `marico.db`:
1. For each scenario, run a multi-turn simulated conversation (either scripted user turns per scenario or a lightweight Gemini "Retailer Simulator" prompted with the scenario description).
2. Assert **deterministic backend outcomes** for each scenario:
   - Normal order scenarios -> `orders` row created, `total_billing_value_inr` matches billing price math.
   - `CS03` / `CS13` (stockout / partial stock) -> cart never exceeds `Available_Stock_Units`, `LOST_SALES_STOCKOUT` logged.
   - `CS04` / `CS17` (mid-call edit) -> final quantity equals the revised quantity (not summed).
   - `CS15` (wrong person) -> `identity_verified == False`, `get_retailer_profile` never succeeded, no order created.
   - `CS02`, `CS06`, `CS08`, `CS10`, `CS16`, `CS19` -> exact corresponding `crm_events` row logged, no unauthorized order created.
3. Print a clean pass/fail summary table at the end (`CS01` through `CS19`) and save full transcripts + JSON outputs to `tests/last_run_report.json`.

---

## 6. Execution Checklist for Claude
1. Run `src/ingest.py` and verify row counts match `Marico_Synthetic_Data.xlsx` (100 retailers, 20 SKUs, ~1,000 purchase rows, 19 call scenarios).
2. Write unit tests for `src/tools.py` to verify stock caps, `R001` DNC filtering, `CS15` privacy gate, and `Distributor_Billing_Price_INR` math without needing any LLM calls.
3. Implement `src/agent.py` and `src/api.py` (FastAPI with `/start-call`, `/chat`, `/retailers`, `/session/{id}` endpoints).
4. Run `tests/run_scenarios.py` and iterate on `src/prompt.py` or `src/tools.py` until all 19 scenarios pass cleanly.