"""Voice layer + console API tests. Sarvam's HTTP API and Gemini are faked; no network, no keys."""
import asyncio
import json

import httpx
from fastapi.testclient import TestClient

import src.api as api
from src import voice
from src.agent import TelecallerAgent
from tests.scenario_data import pick
from tests.test_agent_loop import FakeClient, fc, say


# ------------------------------------------------------------------ routing
def test_reply_language_follows_the_script_actually_written():
    assert voice.reply_language("नमस्ते जी, ऑर्डर बताइए", "Hindi") == "Hindi"
    assert voice.reply_language("नमस्कार, किती हवे?", "Marathi") == "Marathi"
    assert voice.reply_language("Sure, I'll add 6 pieces of Parachute 200 ml.", "Hindi") == "English"  # CS05
    assert voice.reply_language("வணக்கம், Parachute 500 ml எத்தனை?", "Tamil") == "Tamil"
    assert voice.reply_language("নমস্কাৰ, আপোনাৰ অৰ্ডাৰ", "Assamese") == "Assamese"
    assert voice.reply_language("ନମସ୍କାର", "Odia") == "Odia"


def test_every_retailer_language_has_a_route():
    for lang in voice.LANGUAGES.values():
        assert lang.edge_voices or lang.sarvam_code, lang.name  # every language has at least one voice
    assert voice.LANGUAGES["Odia"].edge_voices == ()                 # edge-tts serves no Odia voice
    assert voice.LANGUAGES["Odia"].sarvam_code == "od-IN"           # not or-IN
    assert voice.LANGUAGES["Assamese"].sarvam_code is None          # Bulbul has no Assamese
    assert voice.LANGUAGES["Malayalam"].sarvam_model == "bulbul:v3"  # not on v4-flash


def test_confidence_proxy():
    assert voice.confidence_proxy("", 0.99)[0] == 0.0
    assert voice.confidence_proxy("haan ji", 1.0)[0] >= 0.9
    assert voice.confidence_proxy("das ya barah", 0.3)[0] < 0.6  # below the CS18 threshold


# ------------------------------------------------------------------ Sarvam HTTP contract (mocked)
def _mock_httpx(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(voice.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


def test_sarvam_tts_request_per_language(monkeypatch):
    monkeypatch.setattr(voice, "SARVAM_API_KEY", "k")
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        assert req.headers["api-subscription-key"] == "k"
        return httpx.Response(200, json={"request_id": "x", "audios": ["UklGRg=="]})

    _mock_httpx(monkeypatch, handler)
    for lang in ("Hindi", "Malayalam", "Odia"):
        sp = asyncio.run(voice.synthesize("text", lang, provider="sarvam"))
        assert sp.provider == "sarvam" and sp.mime == "audio/wav" and sp.audio_b64 == "UklGRg=="
    assert seen[0] == {"text": "text", "target_language_code": "hi-IN", "model": "bulbul:v4-flash", "speaker": "shubh_enhi_ads"}
    assert seen[1]["model"] == "bulbul:v3" and seen[1]["speaker"] == "shubh" and seen[1]["target_language_code"] == "ml-IN"
    assert seen[2]["target_language_code"] == "od-IN"


def test_sarvam_tts_failure_falls_back_to_edge(monkeypatch):
    monkeypatch.setattr(voice, "SARVAM_API_KEY", "k")
    _mock_httpx(monkeypatch, lambda req: httpx.Response(500, text="boom"))

    async def fake_edge(text, lang):
        return voice.Speech("ZWRnZQ==", "audio/mpeg", "edge", lang.edge_voices[0], lang.name)

    monkeypatch.setattr(voice, "_edge_tts", fake_edge)
    sp = asyncio.run(voice.synthesize("hello", "Hindi", provider="sarvam"))
    assert sp.provider == "edge" and "500" in sp.fallback_reason


def test_assamese_never_goes_to_sarvam(monkeypatch):
    monkeypatch.setattr(voice, "SARVAM_API_KEY", "k")
    _mock_httpx(monkeypatch, lambda req: (_ for _ in ()).throw(AssertionError("Sarvam must not be called")))

    async def fake_edge(text, lang):
        return voice.Speech("eA==", "audio/mpeg", "edge", lang.edge_voices[0], lang.name)

    monkeypatch.setattr(voice, "_edge_tts", fake_edge)
    sp = asyncio.run(voice.synthesize("নমস্কাৰ", "Assamese", provider="sarvam"))
    assert sp.voice == "as-IN-PriyomNeural" and "no Assamese voice" in sp.fallback_reason


def test_tts_never_raises(monkeypatch):
    async def broken(text, lang):
        raise RuntimeError("offline")

    monkeypatch.setattr(voice, "_edge_tts", broken)
    sp = asyncio.run(voice.synthesize("hello", "Hindi", provider="edge"))
    assert sp.audio_b64 is None and "offline" in sp.fallback_reason


def test_sarvam_stt_request_and_confidence(monkeypatch):
    monkeypatch.setattr(voice, "SARVAM_API_KEY", "k")
    monkeypatch.setattr(voice, "STT_PROVIDER", "sarvam")
    monkeypatch.setattr(voice, "SARVAM_STT_MODEL", "saaras:v4")
    seen = {}

    def handler(req):
        body = req.content.decode("latin-1")
        seen["body"] = body
        return httpx.Response(200, json={"transcript": "पैराशूट के 10 पीस", "language_code": "hi-IN",
                                         "language_probability": 0.97})

    _mock_httpx(monkeypatch, handler)
    t = asyncio.run(voice.transcribe(b"\x1a\x45\xdf\xa3", "turn.webm", "audio/webm"))
    assert 'name="model"' in seen["body"] and "saaras:v4" in seen["body"]
    assert "unknown" in seen["body"] and "Parachute" in seen["body"]  # auto language + brand keyterms
    assert t.language == "Hindi" and t.asr_confidence > 0.9 and t.text.startswith("पैराशूट")


# ------------------------------------------------------------------ console API (fake Gemini, no TTS)
def _client(script, monkeypatch):
    monkeypatch.setattr(voice, "TTS_PROVIDER", "none")
    api._agent = TelecallerAgent(client=FakeClient(script), model="fake")
    return TestClient(api.app)


def test_voice_call_end_to_end(fresh_db, monkeypatch):
    script = [
        [fc("verify_retailer", confirmed=True)], [say("जी, बताइए।")],
        [fc("search_sku_and_stock", query="Parachute 500 ml", requested_qty=15)],
        [fc("update_cart", action="add", sku_id="P001", quantity=15)], [fc("read_back_order")],
        [say("Parachute 500 ml के 15 पीस, कुल 2,640 रुपये। कन्फर्म कर दूँ?")],
        [fc("finalize_order", explicit_confirmation=True)], [fc("end_call", outcome="ORDER_PLACED")],
        [say("धन्यवाद!")],
    ]
    c = _client(script, monkeypatch)
    rid = pick("standard")["retailer_id"]
    r = c.post("/voice/start-call", json={"retailer_id": rid}).json()
    assert "मालिक" in r["reply_text"]  # voice calls open in native script
    sid = r["session_id"]

    t1 = c.post("/voice/turn", data={"session_id": sid, "text_override": "हाँ जी, मैं ही हूँ"}).json()
    assert t1["identity_verified"] is True and t1["asr_confidence"] is None

    t2 = c.post("/voice/turn", data={"session_id": sid, "text_override": "पैराशूट 500 ml के 15 पीस"}).json()
    assert t2["cart"]["lines"][0]["quantity"] == 15 and t2["readback_done"]
    assert t2["cart"]["lines"][0]["retailer_margin_per_unit_inr"] == 44

    t3 = c.post("/voice/turn", data={"session_id": sid, "text_override": "हाँ, कन्फर्म"}).json()
    assert t3["final_order"]["total_billing_value_inr"] == 2640 and t3["call_ended"]
    assert t3["receipt"]["kind"] == "order" and "₹2,640" in t3["receipt"]["text"]


def test_poor_line_toggle_blocks_cart(fresh_db, monkeypatch):
    script = [[fc("verify_retailer", confirmed=True)], [say("जी")],
              [fc("update_cart", action="add", sku_id="P001", quantity=10)], [say("दोबारा बताइए?")]]
    c = _client(script, monkeypatch)
    sid = c.post("/voice/start-call", json={"retailer_id": pick("standard")["retailer_id"]}).json()["session_id"]
    c.post("/voice/turn", data={"session_id": sid, "text_override": "हाँ"})
    t = c.post("/voice/turn", data={"session_id": sid, "text_override": "दस... बारह...", "simulate_poor_line": "true"}).json()
    assert t["low_confidence"] and t["asr_confidence"] == 0.3
    assert t["tool_calls"][0]["result"]["error"] == "LOW_CONFIDENCE_TURN" and not t["cart"]["lines"]


def test_dnc_blocked_and_listed(fresh_db, monkeypatch):
    c = _client([], monkeypatch)
    r = c.post("/voice/start-call", json={"retailer_id": "R001"})
    assert r.status_code == 409 and "do-not-call" in r.json()["detail"]
    rows = c.get("/retailers?include_dnc=true&limit=5").json()
    dnc = [x["retailer_id"] for x in rows if x["do_not_call"]]
    assert dnc == ["R001", "R025", "R082"]
    assert "R001" not in [x["retailer_id"] for x in c.get("/retailers?limit=100").json()]


def test_market_pulse_and_end_call(fresh_db, monkeypatch, tmp_path):
    import src.agent as agent_mod
    cache = tmp_path / "openings.json"  # the OOS shop is Tamil: pre-seed its greeting so no model call is used
    cache.write_text(json.dumps({"Tamil": "வணக்கம்! {name}?"}), encoding="utf-8")
    monkeypatch.setattr(agent_mod, "_OPENING_CACHE", cache)
    script = [[fc("verify_retailer", confirmed=True)], [say("சரி, சொல்லுங்க.")],  # Tamil shop: Tamil reply
              [fc("search_sku_and_stock", query="Parachute 500 ml", requested_qty=10)],
              [fc("log_crm_event", event_type="MARKET_INSIGHT", notes="Competitor buy-2-get-1 on coconut oil")],
              [say("ठीक है, नोट कर लिया।")]]
    c = _client(script, monkeypatch)
    sid = c.post("/voice/start-call", json={"retailer_id": pick("oos_p001")["retailer_id"]}).json()["session_id"]
    c.post("/voice/turn", data={"session_id": sid, "text_override": "haan"})
    c.post("/voice/turn", data={"session_id": sid, "text_override": "Parachute 500 ml 10 chahiye, aur competitor ka offer chal raha hai"})
    p = c.get("/market-pulse").json()
    assert p["lost_sales"][0]["sku_id"] == "P001" and p["lost_sales"][0]["lost_value_inr"] == 10 * 176
    assert p["competitor_insights"][0]["notes"].startswith("Competitor")
    s = c.post("/end-call", json={"session_id": sid}).json()
    assert s["status"] == "ENDED"


def test_native_opening_generated_and_cached(fresh_db, monkeypatch, tmp_path):
    import src.agent as agent_mod
    monkeypatch.setattr(agent_mod, "_OPENING_CACHE", tmp_path / "openings.json")
    tamil = "வணக்கம்! நான் Marico-விலிருந்து AI sales assistant பேசுகிறேன். {SHOP} உரிமையாளரிடம் பேசுகிறேனா?"
    a = TelecallerAgent(client=FakeClient([[say(tamil)]]), model="fake")
    rid = pick("oos_p001")["retailer_id"]  # a Tamil-speaking shop
    sid, greeting = a.start_call(rid, voice=True)
    assert greeting.startswith("வணக்கம்") and "{SHOP}" not in greeting
    assert "Tamil" in json.loads((tmp_path / "openings.json").read_text(encoding="utf-8"))
    b = TelecallerAgent(client=FakeClient([]), model="fake")  # no model call needed the second time
    assert b.start_call(rid, voice=True)[1] == greeting


def test_console_page_is_served(fresh_db, monkeypatch):
    c = _client([], monkeypatch)
    r = c.get("/")
    assert r.status_code == 200 and "AI Telecaller" in r.text
    assert c.get("/app.js").status_code == 200 and c.get("/health").json()["ok"]


def test_sarvam_429_is_retried_then_succeeds(monkeypatch):
    monkeypatch.setattr(voice, "SARVAM_API_KEY", "k")
    monkeypatch.setattr(voice, "RETRY_DELAYS_S", (0.01, 0.01))
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded_error"}})
        return httpx.Response(200, json={"audios": ["UklGRg=="]})

    _mock_httpx(monkeypatch, handler)
    sp = asyncio.run(voice.synthesize("नमस्ते", "Hindi", provider="sarvam"))
    assert sp.provider == "sarvam" and calls["n"] == 3


def test_sarvam_stt_gives_up_with_a_clear_message(monkeypatch):
    monkeypatch.setattr(voice, "SARVAM_API_KEY", "bad")
    monkeypatch.setattr(voice, "STT_PROVIDER", "sarvam")
    monkeypatch.setattr(voice, "RETRY_DELAYS_S", (0.01, 0.01))
    _mock_httpx(monkeypatch, lambda req: httpx.Response(401, text='{"error":"invalid key"}'))
    try:
        asyncio.run(voice.transcribe(b"x", "t.webm", "audio/webm"))
        assert False
    except RuntimeError as e:
        assert "invalid SARVAM_API_KEY" in str(e)


def test_odia_uses_sarvam_even_in_edge_mode(monkeypatch):
    monkeypatch.setattr(voice, "SARVAM_API_KEY", "k")
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"audios": ["UklGRg=="]})

    _mock_httpx(monkeypatch, handler)
    sp = asyncio.run(voice.synthesize("ନମସ୍କାର", "Odia", provider="edge"))
    assert sp.provider == "sarvam" and seen[0]["target_language_code"] == "od-IN"
    assert voice.usage()["tts_chars"] >= len("ନମସ୍କାର")


def test_odia_without_key_says_why(monkeypatch):
    monkeypatch.setattr(voice, "SARVAM_API_KEY", "")
    sp = asyncio.run(voice.synthesize("ନମସ୍କାର", "Odia", provider="edge"))
    assert sp.audio_b64 is None and "SARVAM_API_KEY" in sp.fallback_reason


def test_browser_mime_parameters_are_stripped():
    assert voice.normalise_content_type("audio/webm;codecs=opus", "turn.webm") == "audio/webm"
    assert voice.normalise_content_type("audio/wav", "turn.wav") == "audio/wav"
    assert voice.normalise_content_type("", "turn.wav") == "audio/wav"
    assert voice.normalise_content_type("application/octet-stream", "clip.mp3") == "audio/mpeg"


def test_wav_duration_from_header():
    import struct
    rate, n = 16000, 16000 * 3  # 3 s of silence
    header = b"RIFF" + struct.pack("<I", 36 + n * 2) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
    wav = header + b"data" + struct.pack("<I", n * 2) + b"\x00\x00" * n
    assert abs(voice.audio_seconds(wav, 0) - 3.0) < 0.01


def test_stt_sends_bare_mime_type(monkeypatch):
    monkeypatch.setattr(voice, "SARVAM_API_KEY", "k")
    monkeypatch.setattr(voice, "STT_PROVIDER", "sarvam")
    seen = {}

    def handler(req):
        seen["body"] = req.content.decode("latin-1")
        return httpx.Response(200, json={"transcript": "haan ji", "language_code": "hi-IN"})

    _mock_httpx(monkeypatch, handler)
    asyncio.run(voice.transcribe(b"\x1a\x45", "turn.webm", "audio/webm;codecs=opus"))
    assert "Content-Type: audio/webm\r\n" in seen["body"] and "codecs=opus" not in seen["body"]


# ------------------------------------------------------------------ language switching in voice calls
def test_typed_language_guess():
    assert voice.typed_language("Parachute 500 ml ke 10 piece bhej do", "Hindi") == "Hindi"
    assert voice.typed_language("Please add six pieces of the 200 ml pack", "Hindi") == "English"
    assert voice.typed_language("ശരി, 5 എണ്ണം കൂടി", "Hindi") == "Malayalam"
    assert voice.typed_language("haan", "Hindi") is None  # too short to tell


def test_switch_to_malayalam_is_announced_and_wrong_script_reply_is_rewritten(fresh_db, monkeypatch):
    malayalam = "ശരി, Parachute 500 ml 5 എണ്ണം കൂടി ചേർത്തു. ആകെ 4,576 രൂപ."
    script = [
        [fc("verify_retailer", confirmed=True)], [say("जी, बताइए।")],
        [say("Parachute 500 ml ke 26 piece hain. Total 4,576 rupaye.")],  # slips into Roman Hinglish
        [say(malayalam)],                                                  # the rewrite call
    ]
    c = _client(script, monkeypatch)
    sid = c.post("/voice/start-call", json={"retailer_id": pick("standard")["retailer_id"]}).json()["session_id"]
    c.post("/voice/turn", data={"session_id": sid, "text_override": "हाँ जी, मैं ही हूँ"})
    t = c.post("/voice/turn", data={"session_id": sid, "text_override": "ശരി, അതിന്റെ കൂടെ 5 എണ്ണം എക്സ്ട്രാ"}).json()
    assert t["detected_language"] == "Malayalam"
    assert t["reply_text"] == malayalam and t["reply_language"] == "Malayalam"
    calls = api._agent.client.models.calls
    sent = calls[2]["contents"][-1].parts[0].text
    assert sent.startswith("[Retailer is now speaking Malayalam.")
    assert api._agent._history[sid][-1].parts[0].text == malayalam  # history matches what was spoken


def test_low_confidence_turn_does_not_switch_language(fresh_db, monkeypatch):
    script = [[fc("verify_retailer", confirmed=True)], [say("जी")], [say("माफ़ कीजिए, दोबारा बताइए?")]]
    c = _client(script, monkeypatch)
    sid = c.post("/voice/start-call", json={"retailer_id": pick("standard")["retailer_id"]}).json()["session_id"]
    c.post("/voice/turn", data={"session_id": sid, "text_override": "हाँ"})
    c.post("/voice/turn", data={"session_id": sid, "text_override": "Please add six pieces",
                                "simulate_poor_line": "true"})
    assert api._agent.speaking(sid) == "Hindi"
