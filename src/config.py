"""Central configuration. Values come from environment variables (or a .env file)."""
from __future__ import annotations

import os
from pathlib import Path

try:  # optional dependency; harmless if missing
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_XLSX = Path(os.getenv("MARICO_XLSX", PROJECT_ROOT / "data" / "Marico_Synthetic_Data.xlsx"))
DB_PATH = Path(os.getenv("MARICO_DB_PATH", PROJECT_ROOT / "marico.db"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# gemini-2.5-flash was scheduled for retirement in June 2026, so default to a current 3.x Flash model.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
# Tried in order when the main model is overloaded (429/503) or times out. Once a call falls back,
# it stays on that model for the rest of the call.
GEMINI_FALLBACK_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if m.strip()]
# Per-request timeout. A phone call can't wait a minute for a reply, so fail over quickly.
GEMINI_TIMEOUT_S = float(os.getenv("GEMINI_TIMEOUT_S", "25"))
# If every model is rate-limited, wait up to this long for one to free up instead of failing.
GEMINI_MAX_WAIT_S = float(os.getenv("GEMINI_MAX_WAIT_S", "75"))
# Leave unset to use the model's default temperature (Gemini 3 models are tuned for the default).
GEMINI_TEMPERATURE = os.getenv("GEMINI_TEMPERATURE")
# Optional: "low" cuts latency (matters once this is a live voice call); unset = model default.
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "")

# How the agent writes non-English languages in text mode: "roman" (Hinglish-style, readable by
# judges) or "native" (Devanagari/Tamil script etc., better for Sarvam TTS in Phase 3).
SCRIPT_STYLE = os.getenv("SCRIPT_STYLE", "roman")

# Speech-recognition confidence below which a turn is treated as unreliable (CS18).
ASR_CONFIDENCE_THRESHOLD = float(os.getenv("ASR_CONFIDENCE_THRESHOLD", "0.6"))

# When an order is confirmed, reserve the stock at the distributor so the next call sees it.
RESERVE_STOCK_ON_ORDER = os.getenv("RESERVE_STOCK_ON_ORDER", "true").lower() == "true"

MAX_TOOL_ROUNDS_PER_TURN = int(os.getenv("MAX_TOOL_ROUNDS_PER_TURN", "8"))

# ---- Voice (Phase 3) ----
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
STT_PROVIDER = os.getenv("STT_PROVIDER", "sarvam").lower()      # sarvam | mock (typed turns only)
TTS_PROVIDER = os.getenv("TTS_PROVIDER", "edge").lower()        # edge (free, dev) | sarvam | none
SARVAM_STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")
SARVAM_STT_MODE = os.getenv("SARVAM_STT_MODE", "transcribe")
SARVAM_V4_SPEAKER = os.getenv("SARVAM_V4_SPEAKER", "shubh_enhi_ads")  # bulbul:v4-flash default, male
SARVAM_V3_SPEAKER = os.getenv("SARVAM_V3_SPEAKER", "shubh")           # bulbul:v3 (Malayalam, Odia), male
