# Marico AI Telecalling Agent — Build Specification (Phases 3 & 4)

## 1. Objective & Scope

Extend the working Phase 1 & 2 backend (`marico.db`, deterministic tools, turn-gated `read_back_order` -> `finalize_order`, `asr_confidence` gate, `end_call` tool, and `gemini-3.5-flash-lite` agent) with:

* **Phase 3 (Voice Layer):** Push-to-talk **Sarvam AI STT + TTS** with automatic 10-language routing and a zero-cost **`edge-tts` development toggle** so credits are preserved during testing.
* **Phase 4 (Split-Screen Demo Console):** A clean browser UI served directly by FastAPI showing the live voice call on the left and real-time **Cart, Stock Checks, Tool-Call Logs, Market Pulse, and Simulated WhatsApp Receipt** on the right.

**Strict Constraints:**
* Do **not** modify or weaken any Phase 1 & 2 business rules (identity gate, DNC block on `R001`, stock caps, billing-price math, turn-gated order confirmation, or `asr_confidence` guard).
* Keep the frontend zero-build (single-page HTML + Tailwind CDN + Vanilla JS served via FastAPI `StaticFiles` at `/`) to avoid Node/CORS friction during live judging.

---

## 2. New Files & Updates

```text
marico-telecaller/
├── .env.example                 # Add SARVAM_API_KEY, TTS_PROVIDER, STT_PROVIDER
├── requirements.txt             # Add httpx, python-multipart, edge-tts
├── src/
│   ├── voice.py                 # Sarvam STT/TTS client, 10-language router, edge-tts fallback
│   └── api.py                   # Add /voice/start-call, /voice/turn, /market-pulse, static UI mount
└── static/
    ├── index.html               # Split-screen Demo Console
    └── app.js                   # MediaRecorder push-to-talk, audio playback, live state rendering
```

---

## 3. Phase 3: Voice Layer (`src/voice.py`)

### A. Environment Configuration (`.env`)
```env
SARVAM_API_KEY=your_sarvam_key_here
STT_PROVIDER=sarvam          # "sarvam" (live) or "mock" (dev without mic)
TTS_PROVIDER=edge            # "edge" (₹0 dev mode) or "sarvam" (final rehearsal & live demo)
```

### B. Speech-to-Text (Sarvam REST — Push-to-Talk)
* Use **clip-based REST STT** (not an always-open WebSocket stream) so Sarvam only bills for actual spoken seconds, not silence.
* Call Sarvam's Speech-to-Text REST endpoint (`saaras:v3` / `saaras:v4` with `mode="transcribe"` or `language_code="unknown"` for automatic language + code-switch detection).
* Accept browser `audio/webm` or `audio/wav` uploads from `MediaRecorder`.
* Return `{ "transcript": str, "detected_language": str, "asr_confidence": float }`.
  * Pass `asr_confidence` directly into the existing agent `/chat` turn logic so **CS18 (unclear/noisy speech)** triggers naturally in voice mode.

### C. 10-Language TTS Router (`LANGUAGE_CONFIG`)
`Retailer_Master` spans 10 Indian languages. Route each language cleanly so the app **never crashes** regardless of which retailer a judge selects:

| Retailer `Preferred_Language` | BCP-47 Code | Sarvam TTS Model (`TTS_PROVIDER=sarvam`) | Free Dev Fallback (`TTS_PROVIDER=edge`) |
| :--- | :--- | :--- | :--- |
| Hindi | `hi-IN` | `bulbul:v4-flash` | `hi-IN-MadhurNeural` |
| Tamil | `ta-IN` | `bulbul:v4-flash` | `ta-IN-ValluvarNeural` |
| Gujarati | `gu-IN` | `bulbul:v4-flash` | `gu-IN-NiranjanNeural` |
| Marathi | `mr-IN` | `bulbul:v4-flash` | `mr-IN-ManoharNeural` |
| Telugu | `te-IN` | `bulbul:v4-flash` | `te-IN-MohanNeural` |
| Kannada | `kn-IN` | `bulbul:v4-flash` | `kn-IN-GaganNeural` |
| Bengali | `bn-IN` | `bulbul:v4-flash` | `bn-IN-BashkarNeural` |
| Malayalam | `ml-IN` | `bulbul:v3` *(not on v4-flash)* | `ml-IN-MidhunNeural` |
| Odia | `or-IN` | `bulbul:v3` *(not on v4-flash)* | `en-IN-PrabhatNeural` *(or hi-IN fallback)* |
| Assamese | `as-IN` | **Fallback to `edge-tts` (`en-IN` / `hi-IN`)** *(unsupported by Bulbul)* | `en-IN-PrabhatNeural` |
| English (code-switch) | `en-IN` | `bulbul:v4-flash` | `en-IN-PrabhatNeural` |

* **Dynamic Code-Switching:** If Sarvam STT detects the retailer switched to `en-IN` (e.g., `CS05`), synthesize that turn's reply in `en-IN` (or match the reply's language).
* **Error Resilience:** If Sarvam TTS ever returns a non-200 error or timeout, automatically fall back to `edge-tts` and log a warning—never break a live demo call.

### D. New FastAPI Endpoints (`src/api.py`)
1. `POST /voice/start-call`
   * Input: `{ "retailer_id": "R002" }`
   * Calls existing `start_call(retailer_id)` (which still blocks `Do_Not_Call_Flag = Yes` like `R001`).
   * Synthesizes the opening greeting into base64 audio (`audio/mp3` or `audio/wav`).
   * Returns: `{ session_id, retailer, reply_text, audio_b64, tts_provider, language_code }`.
2. `POST /voice/turn`
   * Input: `multipart/form-data` with `session_id` + `audio` file (or optional `text_override` for text fallback).
   * Runs Sarvam STT -> calls existing `agent.send_message(session_id, transcript, asr_confidence=...)` -> synthesizes agent reply via TTS.
   * Returns: `{ transcript, detected_language, asr_confidence, reply_text, audio_b64, cart, read_back_pending, crm_events, tool_calls, final_order, call_ended }`.
3. `GET /market-pulse`
   * Queries `crm_events` and `orders` in `marico.db` to return aggregated counts/lists of:
     * **Lost Sales from Stockouts** (`LOST_SALES_STOCKOUT`)
     * **Competitor Promo Alerts** (`MARKET_INSIGHT`)
     * **Complaints & Escalations** (`COMPLAINT`, `HUMAN_ESCALATION`)
     * **Callbacks Scheduled** (`CALLBACK_SCHEDULED`) & **DNC Updates** (`DNC_REQUEST`).

---

## 4. Phase 4: Split-Screen Demo Console (`static/index.html` & `static/app.js`)

Serve at `http://localhost:8000/`. Design a clean, high-contrast two-column layout:

### Left Panel: Outbound Call & Voice Controls
1. **Top Status Bar:**
   * Shows active `TTS_PROVIDER` badge (`DEV: edge-tts (Free)` vs `LIVE: Sarvam Bulbul`) and active Gemini model (`gemini-3.5-flash-lite`).
2. **Smart Retailer Queue:**
   * Populated from the backend's priority-ranked dialer list, plus a toggle to show DNC retailers.
   * Each item displays: Retailer Name, City, `Preferred_Language`, `Preferred_Calling_Window`, and Urgency Score.
   * `R001` (and other DNC shops) must display a clear red **`DO NOT CALL`** badge and block dialing (showing the backend's DNC rejection message if clicked).
3. **Call Controls:**
   * **Start Call** / **End Call** buttons.
   * **Push-to-Talk Mic Button** (Click to start recording / Click again to stop & send, using browser `MediaRecorder`).
   * **Barge-in behavior:** Clicking the Mic button while the agent is speaking **immediately stops** current audio playback (`audio.pause()`) so the user can interrupt naturally.
   * **Fallback Text Input Box:** Lets you type a turn if the room is too noisy or mic permissions glitch during live judging.
4. **Live Transcript:**
   * Chat bubbles showing Agent vs. Retailer, with small metadata pills for detected language and `ASR Confidence` (highlighting low-confidence turns in amber).

### Right Panel: Live Backend State & Business Intelligence
Use 3 clean tabs so the screen stays uncluttered:
1. **Tab 1 — Live Cart & Stock:**
   * Displays retailer context (Distributor ID, Identity Verified badge, Read-Back Completed badge).
   * Live itemized table: SKU, Pack Size, Qty, `Distributor_Billing_Price_INR`, Retailer Margin (`MRP - Billing`), Line Total, and **Grand Total (INR)**.
   * When `final_order` is confirmed (or `CALLBACK_SCHEDULED` is logged), automatically render a green **Simulated WhatsApp Receipt Card** showing the formatted message sent to the shopkeeper's phone.
2. **Tab 2 — Tool Calls & Guardrails:**
   * Real-time chronological log of every backend tool call (`verify_retailer`, `search_sku_and_stock`, `update_cart`, `read_back_order`, `finalize_order`, `log_crm_event`) with expandable JSON inputs/outputs. This lets judges verify zero hallucination live.
3. **Tab 3 — Market Pulse (Field Intelligence):**
   * Live-updating cards from `GET /market-pulse`: Stockout Lost Revenue alerts, Competitor Promo sightings (`CS19`), Escalations (`CS06`/`CS10`), and Scheduled Callbacks (`CS02`).

---

## 5. Execution & Verification Checklist for Claude

1. Implement `src/voice.py` with `TTS_PROVIDER=edge` as the default and verify audio synthesis works for at least Hindi, Tamil, Malayalam, and Assamese (fallback).
2. Wire `/voice/start-call`, `/voice/turn`, and `/market-pulse` into `src/api.py` and mount `static/` at `/`.
3. Smoke-test the full browser flow in **free `edge-tts` mode**:
   * Confirm `R001` is blocked from dialing.
   * Confirm `R002` starts a call, plays audio, accepts a push-to-talk (or text) reply, updates the live Cart tab, enforces `read_back_order` before `finalize_order`, and renders the Simulated WhatsApp Receipt.
   * Confirm a stockout or competitor promo updates the **Market Pulse** tab immediately.
4. Switch `TTS_PROVIDER=sarvam` in `.env` and run one 30-second live voice check to confirm Sarvam STT + Bulbul TTS work end-to-end.