"""Agent-loop plumbing tests with a scripted fake Gemini client (no network, no API key)."""
from google.genai import types

from src import db, prompt, tools
from src.agent import TelecallerAgent
from tests.scenario_data import pick


def fc(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def say(text):
    return types.Part(text=text)


class FakeModels:
    def __init__(self, script):
        self.script = list(script)  # each item = list of Parts for one model response
        self.calls = []

    def generate_content(self, model, contents, config=None):
        self.calls.append({"contents": list(contents), "config": config})
        parts = self.script.pop(0)
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
        )


class FakeClient:
    def __init__(self, script):
        self.models = FakeModels(script)


def test_full_order_flow_through_agent(fresh_db):
    script = [
        [fc("verify_retailer", confirmed=True)],
        [fc("get_retailer_profile")],
        [say("Ji, Parachute ka stock kaisa hai?")],
        [fc("search_sku_and_stock", query="Parachute 500 ml")],
        [fc("update_cart", action="add", sku_id="P001", quantity=10, session_id="S-HACKED")],
        [say("10 piece add kar diye.")],
        [fc("update_cart", action="set", sku_id="P001", quantity=15)],
        [fc("read_back_order")],
        [say("Parachute 500 ml ke 15 piece, total 2,640 rupaye. Confirm kar doon?")],
        [fc("finalize_order", explicit_confirmation=True)],
        [fc("end_call", outcome="ORDER_PLACED", summary="15 x P001")],
        [say("Order ho gaya, dhanyavaad!")],
    ]
    agent = TelecallerAgent(client=FakeClient(script), model="fake")
    rid = pick("standard")["retailer_id"]
    sid, greeting = agent.start_call(rid)
    assert "maalik" in greeting

    # nothing about purchases in the system prompt the model sees before verification
    r = agent.send_message(sid, "Haan, main hi maalik hoon")
    sys_prompt = agent.client.models.calls[0]["config"].system_instruction
    r_row = db.query_one("SELECT City, Distributor_ID FROM Retailer_Master WHERE Retailer_ID=?", (rid,))
    assert r_row["City"] not in sys_prompt and r_row["Distributor_ID"] not in sys_prompt
    assert sys_prompt == prompt.system_prompt(tools._retailer(rid)["Retailer_Name"], "Hindi", tools.as_of_date())
    assert [c["name"] for c in r["tool_calls_made"]] == ["verify_retailer", "get_retailer_profile"]

    r = agent.send_message(sid, "Parachute 500 ml ke 10 de dijiye")
    assert r["cart"]["lines"][0]["quantity"] == 10  # injected session_id ignored, real session used

    r = agent.send_message(sid, "Nahi nahi, 15 kar dijiye")
    assert r["cart"]["lines"][0]["quantity"] == 15 and r["final_order"] is None

    r = agent.send_message(sid, "Haan confirm")
    assert r["final_order"]["items"][0]["quantity"] == 15
    assert r["final_order"]["total_billing_value_inr"] == 15 * 176
    assert r["call_ended"] and r["outcome"] == "ORDER_PLACED"
    assert r["reply"] == "Order ho gaya, dhanyavaad!"

    # after the call ends, no more model calls are made
    n = len(agent.client.models.calls)
    assert agent.send_message(sid, "hello?")["call_ended"] and len(agent.client.models.calls) == n


def test_finalize_in_same_turn_as_readback_is_blocked(fresh_db):
    script = [
        [fc("verify_retailer", confirmed=True)],
        [say("Bataiye")],
        [fc("update_cart", action="add", sku_id="P001", quantity=5)],
        [fc("read_back_order")],
        [fc("finalize_order", explicit_confirmation=True)],  # model jumps the gun
        [say("Confirm kar doon?")],
    ]
    agent = TelecallerAgent(client=FakeClient(script), model="fake")
    sid, _ = agent.start_call(pick("standard")["retailer_id"])
    agent.send_message(sid, "haan")
    r = agent.send_message(sid, "Parachute 500 ml 5 piece")
    assert r["tool_calls_made"][-1]["result"]["error"] == "AWAITING_RETAILER_CONFIRMATION"
    assert r["final_order"] is None


def test_low_confidence_turn_blocks_cart(fresh_db):
    script = [
        [fc("verify_retailer", confirmed=True)],
        [say("Bataiye")],
        [fc("update_cart", action="add", sku_id="P001", quantity=10)],
        [say("Maaf kijiye, aapne 10 kaha ya 12?")],
    ]
    agent = TelecallerAgent(client=FakeClient(script), model="fake")
    sid, _ = agent.start_call(pick("standard")["retailer_id"])
    agent.send_message(sid, "haan")
    r = agent.send_message(sid, "parachute ... das ... baarah", asr_confidence=0.3)
    assert r["tool_calls_made"][0]["result"]["error"] == "LOW_CONFIDENCE_TURN"
    assert r["cart"]["lines"] == []
    sent = agent.client.models.calls[2]["contents"][-1].parts[0].text
    assert sent.startswith("[ASR_LOW_CONFIDENCE]")


def test_dnc_retailer_cannot_be_dialled(fresh_db):
    agent = TelecallerAgent(client=FakeClient([]), model="fake")
    try:
        agent.start_call("R001")
        assert False, "should refuse"
    except ValueError as e:
        assert "DO_NOT_CALL" in str(e)


def test_empty_model_reply_gets_fallback(fresh_db):
    agent = TelecallerAgent(client=FakeClient([[say("")]]), model="fake")
    sid, _ = agent.start_call(pick("standard")["retailer_id"])
    assert agent.send_message(sid, "???")["reply"]


class Overloaded(Exception):
    code = 503


def test_falls_back_to_next_model_when_overloaded(fresh_db, monkeypatch):
    monkeypatch.setattr("src.agent.time.sleep", lambda s: None)

    class Models(FakeModels):
        def generate_content(self, model, contents, config):
            if model == "busy-model":
                self.calls.append({"model": model, "contents": list(contents), "config": config})
                raise Overloaded("503 UNAVAILABLE: model is overloaded")
            return super().generate_content(model, contents, config)

    client = FakeClient([])
    client.models = Models([[say("Ji boliye")], [say("Theek hai")]])
    agent = TelecallerAgent(client=client, model="busy-model")
    agent.models = ["busy-model", "lite-model"]
    sid, _ = agent.start_call(pick("standard")["retailer_id"])
    r = agent.send_message(sid, "haan")
    assert r["reply"] == "Ji boliye" and r["model"] == "lite-model"
    busy_calls = sum(1 for c in client.models.calls if c.get("model") == "busy-model")
    agent.send_message(sid, "aur?")  # sticks to the fallback, doesn't retry the busy model
    assert sum(1 for c in client.models.calls if c.get("model") == "busy-model") == busy_calls == 2


def test_non_transient_error_is_raised(fresh_db):
    class Bad(Exception):
        code = 400

    class Models(FakeModels):
        def generate_content(self, model, contents, config):
            raise Bad("400 invalid argument")

    client = FakeClient([])
    client.models = Models([])
    agent = TelecallerAgent(client=client, model="m")
    sid, _ = agent.start_call(pick("standard")["retailer_id"])
    try:
        agent.send_message(sid, "haan")
        assert False
    except Bad:
        pass


def test_quota_exhausted_model_is_skipped_for_later_calls(fresh_db, monkeypatch):
    monkeypatch.setattr("src.agent.time.sleep", lambda s: None)

    class Quota(Exception):
        code = 429

    class Models(FakeModels):
        def generate_content(self, model, contents, config):
            if model == "quota-model":
                self.calls.append({"model": model})
                raise Quota("429 RESOURCE_EXHAUSTED")
            return super().generate_content(model, contents, config)

    client = FakeClient([])
    client.models = Models([[say("Ji")], [say("Ji")]])
    agent = TelecallerAgent(client=client, model="quota-model")
    agent.models = ["quota-model", "lite-model"]
    for _ in range(2):  # two separate calls
        sid, _ = agent.start_call(pick("standard")["retailer_id"])
        assert agent.send_message(sid, "haan")["model"] == "lite-model"
    assert sum(1 for c in client.models.calls if c.get("model") == "quota-model") == 1


def test_ingest_can_rebuild_the_open_database(fresh_db):
    from src import config
    from src.ingest import ingest
    assert db.current_path() == fresh_db
    ingest(config.DATA_XLSX, fresh_db, verbose=False)  # would raise WinError 32 on Windows before the fix
    db.use_database(fresh_db)
    assert db.query_one("SELECT COUNT(*) c FROM Retailer_Master")["c"] == 100


def test_retired_model_404_is_dropped_not_fatal(fresh_db, monkeypatch):
    monkeypatch.setattr("src.agent.time.sleep", lambda s: None)

    class NotFound(Exception):
        code = 404

    class Models(FakeModels):
        def generate_content(self, model, contents, config):
            if model == "retired":
                self.calls.append({"model": model})
                raise NotFound("404 Not Found")
            return super().generate_content(model, contents, config)

    client = FakeClient([])
    client.models = Models([[say("Ji")], [say("Ji")]])
    agent = TelecallerAgent(client=client, model="retired")
    agent.models = ["retired", "ok-model"]
    for _ in range(2):
        sid, _ = agent.start_call(pick("standard")["retailer_id"])
        assert agent.send_message(sid, "haan")["model"] == "ok-model"
    assert sum(1 for c in client.models.calls if c.get("model") == "retired") == 1


def test_waits_when_every_model_is_rate_limited(fresh_db, monkeypatch):
    clock = {"t": 1000.0}
    monkeypatch.setattr("src.agent.time.time", lambda: clock["t"])
    monkeypatch.setattr("src.agent.time.sleep", lambda s: clock.__setitem__("t", clock["t"] + s))

    class Quota(Exception):
        code = 429

    class Models(FakeModels):
        n = 0

        def generate_content(self, model, contents, config):
            Models.n += 1
            if Models.n <= 2:  # both models limited once
                raise Quota("429 RESOURCE_EXHAUSTED ... 'retryDelay': '20s'")
            return super().generate_content(model, contents, config)

    client = FakeClient([])
    client.models = Models([[say("Ji boliye")]])
    agent = TelecallerAgent(client=client, model="a")
    agent.models = ["a", "b"]
    sid, _ = agent.start_call(pick("standard")["retailer_id"])
    t0 = clock["t"]
    assert agent.send_message(sid, "haan")["reply"] == "Ji boliye"
    assert 20 <= clock["t"] - t0 <= 30  # waited for Google's retryDelay, then succeeded


def test_retry_delay_parsing():
    from src.agent import _retry_delay_s
    assert _retry_delay_s(Exception("... 'retryDelay': '37s' ...")) == 38
    assert _retry_delay_s(Exception("429 generic")) == 60
    assert _retry_delay_s(Exception("GenerateRequestsPerDayPerProjectPerModel")) == 3600


def test_waits_out_a_503_spike_on_every_model(fresh_db, monkeypatch):
    """--repeat 3 run: 40/57 runs died with 'All Gemini models failed ... 503 high demand'."""
    clock = {"t": 1000.0}
    monkeypatch.setattr("src.agent.time.time", lambda: clock["t"])
    monkeypatch.setattr("src.agent.time.sleep", lambda s: clock.__setitem__("t", clock["t"] + s))

    class Models(FakeModels):
        n = 0

        def generate_content(self, model, contents, config):
            Models.n += 1
            if Models.n <= 4:  # both models fail twice each
                raise Overloaded("503 UNAVAILABLE: This model is currently experiencing high demand")
            return super().generate_content(model, contents, config)

    client = FakeClient([])
    client.models = Models([[say("Ji boliye")]])
    agent = TelecallerAgent(client=client, model="a")
    agent.models = ["a", "b"]
    sid, _ = agent.start_call(pick("standard")["retailer_id"])
    assert agent.send_message(sid, "haan")["reply"] == "Ji boliye"
