"""Gemini tool-calling conversation loop (text mode).

Phase 3 plugs speech in around `send_message`: STT text (+ its confidence) goes in,
the returned `reply` goes to TTS, and `call_ended` tells telephony to hang up.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

from . import config, prompt, state, tools

try:
    from google import genai
    from google.genai import types
except ImportError as exc:  # pragma: no cover
    raise ImportError("pip install google-genai") from exc


# --------------------------------------------------------------- tool declarations
# session_id is deliberately NOT a model-visible parameter: the agent binds it, so the model
# can never act on another call's session.
_STR = {"type": "string"}
TOOL_SCHEMAS: list[dict] = [
    {
        "name": "verify_retailer",
        "description": "Record whether the person on the line confirmed they are the owner / person who orders "
                       "for this shop. Must be called before any account information is used.",
        "parameters": {"type": "object", "properties": {"confirmed": {"type": "boolean"}}, "required": ["confirmed"]},
    },
    {
        "name": "get_retailer_profile",
        "description": "Retailer's profile, items likely running low with suggested quantities, regular items, "
                       "items unavailable at their distributor, most recent order and one cross-sell (or null). "
                       "Works only after verify_retailer(confirmed=true).",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "search_sku_and_stock",
        "description": "Find catalogue SKUs matching what the retailer said (brand, product, pack size, Hindi words "
                       "like 'chhota'), with billing price, margin and stock at their distributor. If is_ambiguous "
                       "is true, ask the retailer which one.",
        "parameters": {"type": "object", "properties": {
            "query": _STR,
            "requested_qty": {"type": "number",
                              "description": "Quantity the retailer asked for, if they said one (in selling units)."}},
            "required": ["query"]},
    },
    {
        "name": "update_cart",
        "description": "Change the order. action 'add' = new item or explicit increase; 'set' = replace the quantity "
                       "(use when the retailer changes their mind); 'remove' = drop the item. Pass the quantity and "
                       "unit exactly as the retailer said it. Rejects quantities above distributor stock.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "set", "remove"]},
                "sku_id": _STR,
                "quantity": {"type": "number", "description": "Amount as spoken. Omit for remove."},
                "unit": {"type": "string",
                         "enum": ["unit", "dozen", "litre", "ml", "kg", "g", "box", "case", "carton", "peti", "other"],
                         "description": "'unit' = the SKU's selling unit (piece/pack/sachet). Default 'unit'."},
            },
            "required": ["action", "sku_id"],
        },
    },
    {
        "name": "read_back_order",
        "description": "Get the exact current order lines and total to read to the retailer before asking for "
                       "confirmation. Required before finalize_order, and again after any change.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "finalize_order",
        "description": "Place the order. Only after read_back_order AND the retailer explicitly said yes to it.",
        "parameters": {"type": "object", "properties": {"explicit_confirmation": {"type": "boolean"}},
                       "required": ["explicit_confirmation"]},
    },
    {
        "name": "log_crm_event",
        "description": "Record a CRM event: CALLBACK_SCHEDULED (needs callback_time), COMPLAINT, HUMAN_ESCALATION, "
                       "DNC_REQUEST, MARKET_INSIGHT, DISCOUNT_INQUIRY. Notes should be specific and factual.",
        "parameters": {
            "type": "object",
            "properties": {
                "event_type": {"type": "string", "enum": ["CALLBACK_SCHEDULED", "COMPLAINT", "HUMAN_ESCALATION",
                                                          "DNC_REQUEST", "MARKET_INSIGHT", "DISCOUNT_INQUIRY"]},
                "notes": _STR,
                "callback_time": {"type": "string", "description": "e.g. 'today 17:00' or '2026-11-21 11:00'"},
            },
            "required": ["event_type", "notes"],
        },
    },
    {
        "name": "end_call",
        "description": "End the call once the conversation is finished. Refused while the cart holds items "
                       "that were never ordered: place the order with finalize_order first.",
        "parameters": {
            "type": "object",
            "properties": {
                "outcome": {"type": "string", "enum": ["ORDER_PLACED", "CALLBACK_SCHEDULED", "NOT_INTERESTED",
                                                       "ESCALATED_TO_HUMAN", "DNC", "WRONG_PERSON",
                                                       "NO_ORDER_INSIGHT_CAPTURED", "OTHER"]},
                "summary": {"type": "string", "description": "One-line summary for the CRM."},
                "discard_cart": {"type": "boolean",
                                 "description": "Only when the retailer decided not to order what is in the cart."},
            },
            "required": ["outcome"],
        },
    },
]

TOOL_FUNCS: dict[str, Callable[..., dict]] = {
    "verify_retailer": tools.verify_retailer,
    "get_retailer_profile": tools.get_retailer_profile,
    "search_sku_and_stock": tools.search_sku_and_stock,
    "update_cart": tools.update_cart,
    "read_back_order": tools.read_back_order,
    "finalize_order": tools.finalize_order,
    "log_crm_event": tools.log_crm_event,
    "end_call": tools.end_call,
}

OVERLOAD_COOLDOWN_S = 15.0  # 503 "high demand" spikes usually clear within seconds
DEFAULT_429_COOLDOWN_S = 60.0  # free-tier limits are mostly per minute; Google usually tells us the exact wait


def _retry_delay_s(exc: Exception) -> float:
    """Read Google's suggested wait ("retryDelay": "37s") from a 429 error; default 60s."""
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", str(exc))
    if m:
        return float(m.group(1)) + 1
    if "PerDay" in str(exc) or "per day" in str(exc).lower():
        return 3600.0  # daily quota gone: don't keep hammering this model
    return DEFAULT_429_COOLDOWN_S
GOODBYE = "Dhanyavaad! / Thank you!"
FALLBACK_REPLY = {
    "Hindi": "Maaf kijiye, ek baar phir se bataiye?",
    "English": "Sorry, could you say that once more?",
}


_OPENING_CACHE = config.PROJECT_ROOT / ".cache" / "openings.json"


def _load_opening_cache() -> dict:
    try:
        return json.loads(_OPENING_CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_opening_cache(cache: dict) -> None:
    try:
        _OPENING_CACHE.parent.mkdir(exist_ok=True)
        _OPENING_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def run_tool(session_id: str, name: str, args: dict[str, Any] | None) -> dict:
    fn = TOOL_FUNCS.get(name)
    if fn is None:
        return {"ok": False, "error": "UNKNOWN_TOOL", "message": f"No tool named {name}"}
    args = dict(args or {})
    args.pop("session_id", None)
    try:
        return fn(session_id, **args)
    except TypeError as exc:
        return {"ok": False, "error": "BAD_ARGUMENTS", "message": str(exc)}
    except Exception as exc:  # never let a tool crash the call
        return {"ok": False, "error": "TOOL_FAILURE", "message": f"{type(exc).__name__}: {exc}"}


class TelecallerAgent:
    def __init__(self, client: Any | None = None, model: str | None = None):
        if client is None:
            if not config.GEMINI_API_KEY:
                raise RuntimeError("Set GEMINI_API_KEY (see .env.example).")
            client = genai.Client(api_key=config.GEMINI_API_KEY,
                                  http_options=types.HttpOptions(timeout=int(config.GEMINI_TIMEOUT_S * 1000)))
        self.client = client
        self.model = model or config.GEMINI_MODEL
        self.models = [self.model] + [m for m in config.GEMINI_FALLBACK_MODELS if m != self.model]
        self._session_model: dict[str, str] = {}
        self._cooldown_until: dict[str, float] = {}
        self._voice_sessions: set[str] = set()
        self._speaking: dict[str, str] = {}  # language the retailer is speaking now (may differ from profile)
        self._dead: set[str] = set()
        self._history: dict[str, list] = {}
        self._system: dict[str, str] = {}
        self._language: dict[str, str] = {}
        decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                           parameters_json_schema=t["parameters"]) for t in TOOL_SCHEMAS]
        self._tools = [types.Tool(function_declarations=decls)]

    # ---------------------------------------------------------------- public API
    def start_call(self, retailer_id: str, voice: bool = False) -> tuple[str, str]:
        """Open a call. voice=True makes the agent write native script (what TTS needs)."""
        opened = tools.open_session(retailer_id)
        if not opened["ok"]:
            raise ValueError(f"{opened['error']}: {opened['message']}")
        sid = opened["session_id"]
        lang = opened["preferred_language"]
        style = "native" if voice else config.SCRIPT_STYLE
        if style == "native":
            greeting = self._native_opening(lang).format(name=opened["retailer_name"])
        else:
            greeting = prompt.opening_line(opened["retailer_name"], lang)
        self._system[sid] = prompt.system_prompt(opened["retailer_name"], lang, tools.as_of_date(),
                                                 script_style=style, voice=voice)
        self._language[sid] = lang
        self._speaking[sid] = lang
        if voice:
            self._voice_sessions.add(sid)
        self._history[sid] = [types.Content(role="model", parts=[types.Part(text=greeting)])]
        state.log_turn(sid, "agent", greeting)
        return sid, greeting

    def language(self, session_id: str) -> str:
        return self._language.get(session_id, "Hindi")

    def _simple_generate(self, prompt_text: str) -> str:
        """One tool-free generation using the same model failover list. Returns '' on failure."""
        for model in self.models:
            if model in self._dead or self._cooldown_until.get(model, 0) > time.time():
                continue
            try:
                resp = self.client.models.generate_content(model=model, contents=prompt_text)
                return (resp.text or "").strip()
            except Exception as exc:  # noqa: BLE001
                code = getattr(exc, "code", None)
                if code == 404:
                    self._dead.add(model)
                elif code == 429:
                    self._cooldown_until[model] = time.time() + _retry_delay_s(exc)
                elif code not in (500, 503, 504):
                    return ""
        return ""

    def _fix_reply_language(self, reply: str, expected: str) -> str:
        """Voice calls only: if the reply came back in the wrong language or in Roman letters for an Indic
        language, rewrite it once. The voice is chosen from the reply's script, so a slip would be spoken
        by the wrong voice. Keeps the original if the rewrite doesn't fix it."""
        from . import voice as _voice

        if _voice.reply_language(reply, expected) == expected:
            return reply
        script = "plain English" if expected == "English" else f"{expected}, written in {expected}'s native script"
        rewritten = self._simple_generate(
            f"Rewrite this phone-call reply from a sales agent in {script}. Keep the meaning exactly: every "
            "product name, pack size, quantity and rupee amount must stay the same, with numbers as digits and "
            "brand names in Latin letters. The speaker is a man. Reply with the rewritten text only.\n\n" + reply
        )
        if rewritten and _voice.reply_language(rewritten, expected) == expected:
            print(f"[agent] reply rewritten into {expected} (model answered in the wrong language/script)")
            return rewritten
        return reply

    def _native_opening(self, language: str) -> str:
        """Opening line in native script. Hindi/English are fixed; others are translated once by the LLM
        (only the shop name is filled in later, so no account data is ever involved) and cached on disk."""
        if language in prompt.OPENINGS_NATIVE:
            return prompt.OPENINGS_NATIVE[language]
        cache = _load_opening_cache()
        if language in cache:
            return cache[language]
        source = prompt.OPENINGS_ROMAN["English"].replace("{name}", "{SHOP}")
        instruction = (
            f"Translate this phone greeting into natural spoken {language}, written in {language}'s native script. "
            "The speaker is a man. Keep the words 'Marico', 'AI' and 'sales assistant' in Latin letters and keep "
            f"the placeholder {{SHOP}} exactly as it is. Reply with the translated sentence only.\n\n{source}"
        )
        try:
            text = self._simple_generate(instruction)
            from . import voice as _voice  # local import: voice is optional for text mode

            if "{SHOP}" in text and _voice.reply_language(text.replace("{SHOP}", ""), language) == language:
                template = text.replace("{SHOP}", "{name}")
                cache[language] = template
                _save_opening_cache(cache)
                return template
        except Exception as exc:  # noqa: BLE001
            print(f"[agent] could not generate a {language} opening ({exc}); using the Roman one")
        return prompt.OPENINGS_ROMAN.get(language, prompt.OPENINGS_ROMAN["English"])

    def speaking(self, session_id: str) -> str:
        return self._speaking.get(session_id, self.language(session_id))

    def send_message(self, session_id: str, user_text: str, asr_confidence: float | None = None,
                     spoken_language: str | None = None) -> dict:
        """spoken_language: what speech recognition (or the typed text) says the retailer is speaking.
        A change is announced to the model, and in voice calls a reply in the wrong language/script is
        rewritten, because the voice is chosen from the reply's script."""
        if session_id not in self._history:
            raise KeyError(f"Unknown or expired session {session_id}")
        s = state.get(session_id)
        if s["status"] in ("ENDED", "DNC"):
            return self._result(session_id, "", [], call_ended=True)

        low = asr_confidence is not None and asr_confidence < config.ASR_CONFIDENCE_THRESHOLD
        state.begin_user_turn(session_id, low)
        state.log_turn(session_id, "retailer", user_text + (f"  [asr={asr_confidence:.2f}]" if low else ""))
        text = f"[ASR_LOW_CONFIDENCE] {user_text}" if low else user_text
        if spoken_language and not low and spoken_language != self.speaking(session_id):
            self._speaking[session_id] = spoken_language
            script = "" if spoken_language == "English" else f" in {spoken_language} script"
            text = f"[Retailer is now speaking {spoken_language}. Reply in {spoken_language}{script}.] {text}"

        contents = self._history[session_id]
        contents.append(types.Content(role="user", parts=[types.Part(text=text)]))
        calls_made: list[dict] = []
        reply, last_text = "", ""

        for _ in range(config.MAX_TOOL_ROUNDS_PER_TURN):
            response = self._generate(session_id, contents)
            candidate = response.candidates[0] if response.candidates else None
            if candidate is None or candidate.content is None:
                break
            contents.append(candidate.content)  # keeps Gemini 3 thought signatures intact
            fcs = [p.function_call for p in (candidate.content.parts or []) if p.function_call]
            text_parts = [p.text for p in (candidate.content.parts or []) if p.text and not getattr(p, "thought", False)]
            if not fcs:
                reply = " ".join(t.strip() for t in text_parts if t.strip())
                break
            response_parts = []
            for fc in fcs:
                result = run_tool(session_id, fc.name, dict(fc.args or {}))
                calls_made.append({"name": fc.name, "args": dict(fc.args or {}), "result": result})
                state.log_turn(session_id, "tool", json.dumps({"name": fc.name, "args": dict(fc.args or {}),
                                                               "ok": result.get("ok"), "error": result.get("error")}))
                response_parts.append(types.Part.from_function_response(name=fc.name, response={"result": result},
                                                                         id=getattr(fc, "id", None)))
            contents.append(types.Content(role="user", parts=response_parts))
            if text_parts:  # text spoken alongside a tool call; used if the model goes quiet afterwards
                last_text = " ".join(t.strip() for t in text_parts if t.strip())

        ended = state.get(session_id)["status"] in ("ENDED", "DNC")
        if not reply:
            reply = last_text or (GOODBYE if ended else
                                  FALLBACK_REPLY.get(self._language.get(session_id, ""), FALLBACK_REPLY["English"]))
            contents.append(types.Content(role="model", parts=[types.Part(text=reply)]))
        elif session_id in self._voice_sessions:
            fixed = self._fix_reply_language(reply, self.speaking(session_id))
            if fixed != reply:
                reply = fixed
                if contents and contents[-1].role == "model":  # the model "said" what the retailer heard
                    contents[-1] = types.Content(role="model", parts=[types.Part(text=fixed)])
        state.log_turn(session_id, "agent", reply)
        return self._result(session_id, reply, calls_made, call_ended=ended)

    # ---------------------------------------------------------------- internals
    def _config(self, session_id: str) -> "types.GenerateContentConfig":
        kwargs: dict[str, Any] = dict(
            system_instruction=self._system[session_id],
            tools=self._tools,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        if config.GEMINI_TEMPERATURE:
            kwargs["temperature"] = float(config.GEMINI_TEMPERATURE)
        if config.GEMINI_THINKING_LEVEL:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=config.GEMINI_THINKING_LEVEL)
        return types.GenerateContentConfig(**kwargs)

    def _generate(self, session_id: str, contents: list):
        """Call Gemini with failover across self.models.

        503/500/timeout -> retry once, then move this call to the next model.
        429 (rate limit / quota) -> skip that model for every call until Google's retryDelay passes.
        404 (model retired / not available to this key) -> drop it for the rest of the run.
        If every model is cooling down, wait for the first one (up to GEMINI_MAX_WAIT_S).
        """
        last_exc: Exception | None = None
        for _round in range(4):
            start = self.models.index(self._session_model.get(session_id, self.model)) \
                if self._session_model.get(session_id, self.model) in self.models else 0
            tried_any = False
            for model in self.models[start:]:
                if model in self._dead or self._cooldown_until.get(model, 0) > time.time():
                    continue
                tried_any = True
                for attempt in range(2):
                    try:
                        resp = self.client.models.generate_content(model=model, contents=contents,
                                                                   config=self._config(session_id))
                        if model != self._session_model.get(session_id, self.model):
                            print(f"[agent] {session_id}: using fallback model {model}")
                        self._session_model[session_id] = model
                        return resp
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc
                        code = getattr(exc, "code", None)
                        if code == 429:
                            wait = _retry_delay_s(exc)
                            self._cooldown_until[model] = time.time() + wait
                            print(f"[agent] {model}: rate limit/quota hit (429); skipping it for {wait:.0f}s")
                            break
                        if code == 404:
                            self._dead.add(model)
                            print(f"[agent] {model}: not found (404) - retired or not enabled for this key; "
                                  "removing it from the fallback list")
                            break
                        transient = code in (500, 503, 504) or "timeout" in type(exc).__name__.lower() \
                            or "timed out" in str(exc).lower()
                        if not transient:
                            raise
                        if attempt == 0:
                            time.sleep(1.5)
                        else:
                            # Overloaded ("high demand") or timed out twice: rest this model briefly so the
                            # waiting step below can retry it instead of failing the call outright.
                            self._cooldown_until[model] = time.time() + OVERLOAD_COOLDOWN_S
                            print(f"[agent] {model} overloaded ({str(exc)[:80]}); resting it {OVERLOAD_COOLDOWN_S:.0f}s, "
                                  "trying next model")
            # nothing worked this round: wait for the earliest cooldown if it's short enough
            live = [m for m in self.models if m not in self._dead]
            if not live:
                break
            soonest = min(self._cooldown_until.get(m, 0) for m in live)
            wait = soonest - time.time()
            if wait <= 0 and tried_any:
                break
            if wait > config.GEMINI_MAX_WAIT_S:
                break
            print(f"[agent] all models busy; waiting {max(wait, 0):.0f}s for quota to free up")
            time.sleep(max(wait, 0) + 0.5)
            self._session_model.pop(session_id, None)  # retry from the top of the list
        if last_exc is None:
            raise RuntimeError("Every configured Gemini model is rate-limited. Wait a minute or add a model to "
                               "GEMINI_FALLBACK_MODELS.")
        raise RuntimeError(f"All Gemini models failed. Last error: {last_exc}")

    def model_for(self, session_id: str) -> str:
        return self._session_model.get(session_id, self.model)

    def _result(self, session_id: str, reply: str, calls: list[dict], call_ended: bool) -> dict:
        snap = tools.session_snapshot(session_id)
        return {
            "session_id": session_id,
            "reply": reply,
            "tool_calls_made": calls,
            "cart": snap["cart"],
            "crm_events": snap["crm_events"],
            "final_order": snap["final_order"],
            "call_ended": call_ended,
            "outcome": snap["outcome"],
            "model": self.model_for(session_id),
        }

    def transcript(self, session_id: str) -> list[dict]:
        return state.transcript(session_id)


def process_user_turn(agent: TelecallerAgent, session_id: str, user_text: str,
                      asr_confidence: float | None = None) -> str:
    """The narrow interface Phase 3 (Sarvam STT/TTS) needs: text in, text out."""
    return agent.send_message(session_id, user_text, asr_confidence)["reply"]
