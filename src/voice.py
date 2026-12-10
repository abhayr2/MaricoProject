"""Voice layer: Sarvam speech-to-text, Sarvam / edge-tts text-to-speech, per-language routing.

Providers (set in .env):
  STT_PROVIDER = sarvam | mock          mock = text-only turns (no microphone needed)
  TTS_PROVIDER = edge | sarvam | none   edge = free Microsoft Edge voices for development
                                        none = no audio (tests / offline)

Facts this module relies on (Sarvam docs, checked Dec 2026):
  * STT  POST https://api.sarvam.ai/speech-to-text, multipart, header api-subscription-key,
         max 30 s per request, WebM/OGG/WAV/MP3/M4A accepted, default model saaras:v4.
         Response: transcript, language_code, language_probability (only when auto-detecting).
         There is NO transcript-confidence score, so asr_confidence here is a proxy (see below).
  * TTS  POST https://api.sarvam.ai/text-to-speech, JSON, max 2,500 chars, returns base64 WAV in "audios".
         bulbul:v4-flash: Hindi, English, Bengali, Gujarati, Kannada, Marathi, Punjabi, Tamil, Telugu.
         bulbul:v3: adds Malayalam and Odia. Neither model speaks Assamese.
         Odia's code is od-IN (not or-IN). Speaker names differ per model (v3 "shubh" is invalid
         on v4-flash and vice versa - wrong pairing returns HTTP 400).
  * Bulbul pronounces Indic words best in native script, so voice sessions ask the LLM for native script.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
from dataclasses import dataclass, field

import httpx

from . import config

log = logging.getLogger("voice")

SARVAM_API_KEY = config.SARVAM_API_KEY
STT_PROVIDER = config.STT_PROVIDER
TTS_PROVIDER = config.TTS_PROVIDER
SARVAM_STT_MODEL = config.SARVAM_STT_MODEL
SARVAM_STT_MODE = config.SARVAM_STT_MODE
SARVAM_V4_SPEAKER = config.SARVAM_V4_SPEAKER
SARVAM_V3_SPEAKER = config.SARVAM_V3_SPEAKER
SARVAM_BASE = "https://api.sarvam.ai"

# Sarvam returns 429 (rate limit) or 503 (busy) and asks clients to retry with exponential backoff.
# Kept short: a caller on the line can't wait long, and TTS has edge-tts to fall back on.
RETRY_DELAYS_S = (0.8, 2.0)

# Rough spend tracking for the console (Sarvam bills TTS per character, STT per second of audio).
TTS_INR_PER_10K_CHARS = 30.0
STT_INR_PER_HOUR = 30.0
USAGE = {"tts_chars": 0, "stt_requests": 0, "stt_seconds": 0.0, "retries": 0, "errors": 0}

_EXT_TYPES = {"wav": "audio/wav", "mp3": "audio/mpeg", "webm": "audio/webm", "ogg": "audio/ogg",
              "m4a": "audio/mp4", "mp4": "audio/mp4", "flac": "audio/flac", "aac": "audio/aac"}


def normalise_content_type(content_type: str | None, filename: str = "") -> str:
    """Sarvam matches the bare MIME type, so 'audio/webm;codecs=opus' is rejected. Drop parameters,
    and fall back to the file extension when the browser sent nothing useful."""
    base = (content_type or "").split(";")[0].strip().lower()
    if base and base != "application/octet-stream":
        return base
    return _EXT_TYPES.get(filename.rsplit(".", 1)[-1].lower(), "application/octet-stream")


def audio_seconds(audio: bytes, default: float) -> float:
    """Duration of a PCM WAV clip from its header (used for the spend estimate); `default` otherwise."""
    if len(audio) > 44 and audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
        byte_rate = int.from_bytes(audio[28:32], "little")
        if byte_rate:
            return (len(audio) - 44) / byte_rate
    return default


async def _post_with_retry(client: httpx.AsyncClient, url: str, **kwargs) -> httpx.Response:
    last: Exception | None = None
    for attempt in range(len(RETRY_DELAYS_S) + 1):
        try:
            r = await client.post(url, **kwargs)
            if r.status_code not in (429, 503) or attempt == len(RETRY_DELAYS_S):
                return r
            wait = RETRY_DELAYS_S[attempt]
            try:
                wait = max(wait, min(float(r.headers.get("retry-after", 0)), 5.0))
            except ValueError:
                pass
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last = exc
            if attempt == len(RETRY_DELAYS_S):
                raise
            wait = RETRY_DELAYS_S[attempt]
        USAGE["retries"] += 1
        log.warning("Sarvam %s busy/limited; retrying in %.1fs", url.rsplit("/", 1)[-1], wait)
        await asyncio.sleep(wait)
    raise RuntimeError(f"Sarvam request failed: {last}")


def _explain(r: httpx.Response, what: str) -> str:
    USAGE["errors"] += 1
    hint = {401: "invalid SARVAM_API_KEY", 403: "key not allowed / credits exhausted",
            429: "rate limit still hit after retries", 503: "Sarvam busy after retries"}.get(r.status_code, "")
    return f"Sarvam {what} {r.status_code}{' (' + hint + ')' if hint else ''}: {r.text[:240]}"


# Brand names Saaras v4 should expect (keyterm prompting improves recognition of these words).
KEYTERMS = ["Marico", "Parachute", "Saffola", "Saffola Gold", "Nihar", "Livon", "Set Wet", "Advansed"]


@dataclass(frozen=True)
class Lang:
    name: str
    sarvam_code: str | None          # None = Sarvam TTS can't speak it
    sarvam_model: str | None
    edge_voices: tuple[str, ...]     # tried in order; all male to match the agent's masculine Hindi forms
    stt_code: str                    # code Sarvam STT reports for it


LANGUAGES: dict[str, Lang] = {
    "Hindi":     Lang("Hindi", "hi-IN", "bulbul:v4-flash", ("hi-IN-MadhurNeural",), "hi-IN"),
    "Tamil":     Lang("Tamil", "ta-IN", "bulbul:v4-flash", ("ta-IN-ValluvarNeural",), "ta-IN"),
    "Gujarati":  Lang("Gujarati", "gu-IN", "bulbul:v4-flash", ("gu-IN-NiranjanNeural",), "gu-IN"),
    "Marathi":   Lang("Marathi", "mr-IN", "bulbul:v4-flash", ("mr-IN-ManoharNeural",), "mr-IN"),
    "Telugu":    Lang("Telugu", "te-IN", "bulbul:v4-flash", ("te-IN-MohanNeural",), "te-IN"),
    "Kannada":   Lang("Kannada", "kn-IN", "bulbul:v4-flash", ("kn-IN-GaganNeural",), "kn-IN"),
    "Bengali":   Lang("Bengali", "bn-IN", "bulbul:v4-flash", ("bn-IN-BashkarNeural",), "bn-IN"),
    "Malayalam": Lang("Malayalam", "ml-IN", "bulbul:v3", ("ml-IN-MidhunNeural",), "ml-IN"),
    # Edge-tts does not serve Odia (or-IN voices close the connection before any audio), so Odia is
    # always spoken by Sarvam when a key is set, even with TTS_PROVIDER=edge.
    "Odia":      Lang("Odia", "od-IN", "bulbul:v3", (), "od-IN"),
    # No Sarvam voice. Edge's Assamese voice exists on Azure; if Edge doesn't serve it, Bengali script is
    # close enough to be read by the Bengali voice as a last resort.
    "Assamese":  Lang("Assamese", None, None, ("as-IN-PriyomNeural", "as-IN-YashicaNeural", "bn-IN-BashkarNeural"),
                      "as-IN"),
    "English":   Lang("English", "en-IN", "bulbul:v4-flash", ("en-IN-PrabhatNeural",), "en-IN"),
}
_BY_CODE = {l.stt_code: l.name for l in LANGUAGES.values()} | {"or-IN": "Odia"}

# Unicode blocks -> language (Devanagari and Bengali scripts are shared, resolved with the call's language)
_SCRIPTS = [
    (0x0900, 0x097F, ("Hindi", "Marathi")),
    (0x0980, 0x09FF, ("Bengali", "Assamese")),
    (0x0A80, 0x0AFF, ("Gujarati",)),
    (0x0B00, 0x0B7F, ("Odia",)),
    (0x0B80, 0x0BFF, ("Tamil",)),
    (0x0C00, 0x0C7F, ("Telugu",)),
    (0x0C80, 0x0CFF, ("Kannada",)),
    (0x0D00, 0x0D7F, ("Malayalam",)),
]


def language_from_code(code: str | None) -> str | None:
    return _BY_CODE.get(code or "")


def reply_language(text: str, call_language: str) -> str:
    """Which voice should speak this reply? Decided from the script the agent actually wrote,
    so a switch to English mid-call (CS05) is spoken by an English voice."""
    counts: dict[tuple[str, ...], int] = {}
    latin = 0
    for ch in text:
        cp = ord(ch)
        if ch.isascii() and ch.isalpha():
            latin += 1
            continue
        for lo, hi, langs in _SCRIPTS:
            if lo <= cp <= hi:
                counts[langs] = counts.get(langs, 0) + 1
                break
    indic = sum(counts.values())
    if indic == 0 or indic < 0.2 * (indic + latin):
        return "English" if latin else call_language
    langs = max(counts, key=counts.get)
    return call_language if call_language in langs else langs[0]


_HINDI_MARKERS = {"hai", "hain", "hoon", "hun", "aap", "aapka", "kya", "ji", "ke", "ka", "ki", "karna", "kar",
                  "dijiye", "nahi", "haan", "theek", "bhej", "do", "dena", "liye", "mein", "aur", "bhi", "kitna",
                  "chahiye", "wala", "wali", "piece", "rupaye", "paisa", "bas"}


def typed_language(text: str, call_language: str) -> str | None:
    """Language of a typed (not spoken) retailer turn: Indic script decides directly; Latin text with
    Hindi function words is Romanised Hindi; other Latin text is English. None if too short to tell."""
    words = [w.lower() for w in "".join(c if c.isalpha() or c.isspace() else " " for c in text).split()]
    if not words:
        return None
    lang = reply_language(text, call_language)
    if lang != "English":
        return lang
    if len(words) < 2:
        return None
    hindi = sum(w in _HINDI_MARKERS for w in words) / len(words)
    if hindi >= 0.15:
        return call_language if call_language in ("Hindi", "Marathi") else "Hindi"
    return "English"


# ------------------------------------------------------------------------------------ STT
@dataclass
class Transcript:
    text: str
    language: str | None
    language_code: str | None
    asr_confidence: float
    confidence_source: str
    provider: str
    raw: dict = field(default_factory=dict)


def confidence_proxy(text: str, language_probability: float | None) -> tuple[float, str]:
    """Sarvam returns no transcript confidence. Proxy: empty/1-character transcripts are unusable;
    otherwise scale Sarvam's language-detection probability (noisy or mumbled audio lowers it)."""
    t = (text or "").strip()
    if len(t) < 2:
        return 0.0, "empty transcript"
    if language_probability is None:
        return 0.9, "no language_probability returned"
    return round(0.3 + 0.65 * float(language_probability), 2), "proxy from language_probability"


async def transcribe(audio: bytes, filename: str, content_type: str) -> Transcript:
    if STT_PROVIDER != "sarvam":
        raise RuntimeError("STT_PROVIDER is not 'sarvam'; send text_override instead of audio.")
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set.")
    data = {"model": SARVAM_STT_MODEL, "mode": SARVAM_STT_MODE, "language_code": "unknown"}
    if SARVAM_STT_MODEL.endswith("v4"):
        data["keyterms"] = json.dumps(KEYTERMS)
    content_type = normalise_content_type(content_type, filename)
    files = {"file": (filename, audio, content_type)}
    headers = {"api-subscription-key": SARVAM_API_KEY}
    USAGE["stt_requests"] += 1
    USAGE["stt_seconds"] += audio_seconds(audio, len(audio) / 4000)
    async with httpx.AsyncClient(timeout=20) as client:
        r = await _post_with_retry(client, f"{SARVAM_BASE}/speech-to-text", data=data, files=files, headers=headers)
        if r.status_code in (400, 422) and "keyterms" in data:  # older model / param not accepted
            data.pop("keyterms")
            files = {"file": (filename, audio, content_type)}
            r = await _post_with_retry(client, f"{SARVAM_BASE}/speech-to-text", data=data, files=files,
                                       headers=headers)
    if r.status_code != 200:
        raise RuntimeError(_explain(r, "STT"))
    body = r.json()
    text = body.get("transcript") or ""
    conf, source = confidence_proxy(text, body.get("language_probability"))
    code = body.get("language_code")
    return Transcript(text, language_from_code(code), code, conf, source, "sarvam", body)


# ------------------------------------------------------------------------------------ TTS
@dataclass
class Speech:
    audio_b64: str | None
    mime: str | None
    provider: str
    voice: str | None
    language: str
    fallback_reason: str | None = None

    def as_dict(self) -> dict:
        return {"audio_b64": self.audio_b64, "audio_mime": self.mime, "tts_provider": self.provider,
                "tts_voice": self.voice, "tts_language": self.language, "tts_fallback_reason": self.fallback_reason}


async def _sarvam_tts(text: str, lang: Lang) -> Speech:
    speaker = SARVAM_V4_SPEAKER if lang.sarvam_model == "bulbul:v4-flash" else SARVAM_V3_SPEAKER
    payload = {"text": text[:2500], "target_language_code": lang.sarvam_code, "model": lang.sarvam_model,
               "speaker": speaker}
    headers = {"api-subscription-key": SARVAM_API_KEY, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=20) as client:
        r = await _post_with_retry(client, f"{SARVAM_BASE}/text-to-speech", json=payload, headers=headers)
        if r.status_code in (400, 422) and "target_language_code" in r.text:
            # some doc pages name the field language_code; accept either
            payload["language_code"] = payload.pop("target_language_code")
            r = await _post_with_retry(client, f"{SARVAM_BASE}/text-to-speech", json=payload, headers=headers)
    if r.status_code != 200:
        raise RuntimeError(_explain(r, "TTS"))
    USAGE["tts_chars"] += len(payload["text"])
    audios = r.json().get("audios") or []
    if not audios:
        raise RuntimeError("Sarvam TTS returned no audio")
    return Speech("".join(audios), "audio/wav", "sarvam", f"{lang.sarvam_model}/{speaker}", lang.name)


async def _edge_tts(text: str, lang: Lang) -> Speech:
    if not lang.edge_voices:
        raise RuntimeError(f"edge-tts has no {lang.name} voice; set SARVAM_API_KEY to speak {lang.name}")
    import edge_tts  # imported lazily: optional dependency

    errors = []
    for voice in lang.edge_voices:
        try:
            chunks = []
            async for msg in edge_tts.Communicate(text, voice).stream():
                if msg["type"] == "audio":
                    chunks.append(msg["data"])
            if chunks:
                note = None if voice == lang.edge_voices[0] else f"primary voice unavailable ({'; '.join(errors)})"
                return Speech(base64.b64encode(b"".join(chunks)).decode(), "audio/mpeg", "edge", voice,
                              lang.name, note)
            errors.append(f"{voice}: no audio")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{voice}: {type(exc).__name__}")
    raise RuntimeError("edge-tts failed: " + "; ".join(errors))


async def synthesize(text: str, language: str, provider: str | None = None) -> Speech:
    """Speak `text` in `language`. Never raises: falls back sarvam -> edge -> no audio."""
    provider = (provider or TTS_PROVIDER).lower()
    lang = LANGUAGES.get(language, LANGUAGES["Hindi"])
    if not text.strip() or provider == "none":
        return Speech(None, None, "none", None, lang.name, "TTS disabled" if provider == "none" else None)
    reason = None
    # Languages edge-tts can't speak (Odia) go to Sarvam whenever a key exists, even in edge mode.
    use_sarvam = provider == "sarvam" or (not lang.edge_voices and lang.sarvam_code is not None)
    if use_sarvam:
        if not SARVAM_API_KEY:
            reason = "SARVAM_API_KEY not set"
        elif lang.sarvam_code is None:
            reason = f"Sarvam has no {lang.name} voice"
        else:
            try:
                return await _sarvam_tts(text, lang)
            except Exception as exc:  # noqa: BLE001 - never break a live call over TTS
                reason = str(exc)[:200]
                log.warning("Sarvam TTS failed, falling back to edge-tts: %s", reason)
    try:
        speech = await _edge_tts(text, lang)
        if reason:
            speech.fallback_reason = reason + (f"; {speech.fallback_reason}" if speech.fallback_reason else "")
        return speech
    except Exception as exc:  # noqa: BLE001
        log.warning("edge-tts failed: %s", exc)
        return Speech(None, None, "none", None, lang.name, f"{reason + '; ' if reason else ''}{exc}"[:300])


def usage() -> dict:
    """Approximate Sarvam spend since the server started (Sarvam bills STT per second, rounded up per
    request, and TTS per character). A guide only: check the Sarvam dashboard for the real balance."""
    stt_billed = USAGE["stt_seconds"] + USAGE["stt_requests"] * 0.5  # per-request rounding up
    inr = USAGE["tts_chars"] / 10_000 * TTS_INR_PER_10K_CHARS + stt_billed / 3600 * STT_INR_PER_HOUR
    return {**USAGE, "stt_seconds": round(USAGE["stt_seconds"], 1), "sarvam_inr_est": round(inr, 2)}


def status() -> dict:
    return {
        "stt_provider": STT_PROVIDER,
        "tts_provider": TTS_PROVIDER,
        "sarvam_key_set": bool(SARVAM_API_KEY),
        "stt_model": SARVAM_STT_MODEL if STT_PROVIDER == "sarvam" else None,
        "sarvam_usage": usage(),
    }
