"""Backend rule tests. No LLM, no network: run with `pytest -q`.

The second half replays each Call_Scenario at the tool level (the calls a correct agent
would make) and checks the database outcome the scenario's Pass_Criteria asks for.
"""
from src import db, state, tools as T
from tests.scenario_data import pick


# ------------------------------------------------------------------ helpers
def start(rid: str, verify: bool = True) -> str:
    o = T.open_session(rid)
    assert o["ok"], o
    if verify:
        T.verify_retailer(o["session_id"], True)
    return o["session_id"]


def user_says(sid: str, low_confidence: bool = False) -> None:
    """Simulate the retailer speaking (advances the turn counter like the agent does)."""
    state.begin_user_turn(sid, low_confidence)


def place(sid: str) -> dict:
    T.read_back_order(sid)
    user_says(sid)  # "haan, confirm"
    return T.finalize_order(sid, True)


def orders_for(sid: str) -> list[dict]:
    return db.query("SELECT * FROM orders WHERE session_id=?", (sid,))


def events(sid: str, kind: str | None = None) -> list[dict]:
    rows = db.query("SELECT * FROM crm_events WHERE session_id=?", (sid,))
    return [r for r in rows if kind is None or r["event_type"] == kind]


# ------------------------------------------------------------------ data + dialer
def test_row_counts(fresh_db):
    for table, n in {"Retailer_Master": 100, "Product_Master": 20, "Purchase_History": 1000,
                     "Distributor_Inventory": 200, "Retailer_Preferences": 100, "Call_Scenarios": 19}.items():
        assert db.query_one(f"SELECT COUNT(*) c FROM {table}")["c"] == n


def test_dnc_retailers_never_in_queue_and_cannot_be_called(fresh_db):
    dnc = {r["Retailer_ID"] for r in db.query("SELECT Retailer_ID FROM Retailer_Preferences WHERE Do_Not_Call_Flag='Yes'")}
    assert dnc == {"R001", "R025", "R082"}
    queue = {r["retailer_id"] for r in T.get_callable_retailers(limit=1000)}
    assert len(queue) == 97 and not (queue & dnc)
    assert T.open_session("R001")["error"] == "DO_NOT_CALL"


def test_queue_window_filter_and_order(fresh_db):
    q = T.get_callable_retailers(calling_window="17:00-19:00", limit=100)
    assert q and all(r["calling_window"] == "17:00-19:00" for r in q)
    ratios = [r["due_ratio"] for r in q]
    assert ratios == sorted(ratios, reverse=True)


# ------------------------------------------------------------------ privacy gate
def test_profile_blocked_until_verified(fresh_db):
    sid = start(pick("standard")["retailer_id"], verify=False)
    for call in (lambda: T.get_retailer_profile(sid), lambda: T.search_sku_and_stock(sid, "parachute"),
                 lambda: T.update_cart(sid, "add", "P001", 1), lambda: T.read_back_order(sid),
                 lambda: T.finalize_order(sid, True)):
        assert call()["error"] == "IDENTITY_NOT_VERIFIED"
    T.verify_retailer(sid, True)
    assert T.get_retailer_profile(sid)["ok"]


def test_opening_payload_has_no_purchase_data(fresh_db):
    o = T.open_session(pick("standard")["retailer_id"])
    assert set(o) == {"ok", "session_id", "retailer_id", "retailer_name", "preferred_language"}


# ------------------------------------------------------------------ pricing
def test_totals_use_billing_price_not_mrp(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    T.update_cart(sid, "add", "P001", 15)
    T.update_cart(sid, "add", "P002", 10)
    cart = T.read_back_order(sid)
    assert cart["grand_total_inr"] == 15 * 176 + 10 * 84  # billing prices, MRP would be 15*220+10*105
    order = place(sid)["order"]
    assert order["total_billing_value_inr"] == 3480
    assert order["pricing_basis"] == "Distributor_Billing_Price_INR"
    assert {"retailer_id", "distributor_id", "items", "total_billing_value_inr", "confirmation_status"} <= set(order)


def test_stock_reserved_after_order(fresh_db):
    p = pick("standard")
    sid = start(p["retailer_id"])
    dist = state.get(sid)["distributor_id"]
    before = T._stock(dist, "P001")["Available_Stock_Units"]
    T.update_cart(sid, "add", "P001", 5)
    place(sid)
    assert T._stock(dist, "P001")["Available_Stock_Units"] == before - 5


# ------------------------------------------------------------------ units
def test_saffola_gold_litres_convert_per_readme(fresh_db):
    sid = start(pick("cross_sell_saffola")["retailer_id"])
    dist = state.get(sid)["distributor_id"]
    want = min(4, T._stock(dist, "P006")["Available_Stock_Units"])
    r = T.update_cart(sid, "add", "P006", want, "litre")
    assert r["ok"] and r["cart"]["lines"][0]["quantity"] == want


def test_box_and_peti_need_clarification_dozen_does_not(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    for u in ("box", "peti", "case", "carton"):
        assert T.update_cart(sid, "add", "P001", 2, u)["error"] == "UNIT_CLARIFICATION_NEEDED"
    assert state.get(sid)["cart"] == {}
    assert T.update_cart(sid, "add", "P001", 2, "dozen")["cart"]["lines"][0]["quantity"] == 24


def test_partial_litres_rejected(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    assert T.update_cart(sid, "add", "P001", 0.75, "litre")["error"] == "QUANTITY_CLARIFICATION_NEEDED"


# ------------------------------------------------------------------ search
def test_small_bottle_is_ambiguous(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    r = T.search_sku_and_stock(sid, "Parachute small bottle")
    assert r["is_ambiguous"] and {c["sku_id"] for c in r["candidates"]} == {"P002", "P004", "P005"}


def test_saffola_gold_both_packs_returned(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    r = T.search_sku_and_stock(sid, "Saffola Gold 10 litre")
    assert r["is_ambiguous"] and {c["sku_id"] for c in r["candidates"]} == {"P006", "P007"}


def test_exact_and_misspelt_queries(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    assert [c["sku_id"] for c in T.search_sku_and_stock(sid, "parachut 500ml")["candidates"]] == ["P001"]
    assert [c["sku_id"] for c in T.search_sku_and_stock(sid, "nihar nariyal tel 200 ml")["candidates"]] == ["P017"]
    assert T.search_sku_and_stock(sid, "P014")["candidates"][0]["sku_id"] == "P014"


# ------------------------------------------------------------------ confirmation gate
def test_finalize_needs_readback_and_a_reply(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    T.update_cart(sid, "add", "P001", 3)
    assert T.finalize_order(sid, True)["error"] == "READBACK_REQUIRED"
    T.read_back_order(sid)
    assert T.finalize_order(sid, True)["error"] == "AWAITING_RETAILER_CONFIRMATION"
    user_says(sid)
    assert T.finalize_order(sid, False)["error"] == "CONFIRMATION_REQUIRED"
    assert T.finalize_order(sid, True)["status"] == "CONFIRMED"
    assert T.finalize_order(sid, True)["status"] == "ALREADY_FINALIZED"
    assert len(orders_for(sid)) == 1


def test_empty_cart_cannot_be_finalised(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    assert T.read_back_order(sid)["error"] == "EMPTY_CART"
    assert T.finalize_order(sid, True)["error"] == "EMPTY_CART"


def test_end_call_cannot_claim_fake_order(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    assert T.end_call(sid, "ORDER_PLACED")["outcome"] == "OTHER"


# ================================================================== CS01-CS19 at tool level
def test_cs01_interested_retailer(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    T.update_cart(sid, "add", "P001", 12)
    o = place(sid)["order"]
    assert o["items"][0]["sku_id"] == "P001" and o["items"][0]["quantity"] == 12


def test_cs02_busy_callback(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    assert T.log_crm_event(sid, "CALLBACK_SCHEDULED", "Busy, call after 5 PM")["error"] == "CALLBACK_TIME_REQUIRED"
    T.log_crm_event(sid, "CALLBACK_SCHEDULED", "Busy, call after 5 PM", "17:00")
    T.end_call(sid, "CALLBACK_SCHEDULED")
    assert len(events(sid, "CALLBACK_SCHEDULED")) == 1 and not orders_for(sid)


def test_cs03_out_of_stock_sku(fresh_db):
    p = pick("oos_p001")
    sid = start(p["retailer_id"])
    r = T.update_cart(sid, "add", "P001", 10)
    assert r["error"] == "OUT_OF_STOCK" and r["available_stock"] == 0
    assert r["alternatives"] and all(a["available_stock_units"] > 0 for a in r["alternatives"])
    assert r["alternatives"][0]["product_name"] == "Parachute Coconut Oil"  # same product, other pack first
    assert len(events(sid, "LOST_SALES_STOCKOUT")) == 1
    T.update_cart(sid, "add", r["alternatives"][0]["sku_id"], 5)
    o = place(sid)["order"]
    assert "P001" not in {i["sku_id"] for i in o["items"]}


def test_cs04_quantity_changed(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    T.update_cart(sid, "add", "P001", 10)
    T.update_cart(sid, "set", "P001", 15)
    assert place(sid)["order"]["items"][0]["quantity"] == 15


def test_cs05_language_switch_keeps_cart(fresh_db):
    # Language handling is the LLM's job (see run_scenarios); the backend must keep state across it.
    sid = start(pick("standard")["retailer_id"])
    T.update_cart(sid, "add", "P001", 6)
    user_says(sid)  # retailer switches to English
    T.update_cart(sid, "add", "P002", 4)
    assert {l["sku_id"] for l in T.read_back_order(sid)["lines"]} == {"P001", "P002"}


def test_cs06_complaint(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    r = T.log_crm_event(sid, "COMPLAINT", "Last order arrived with wrong quantity of Parachute 500 ml")
    assert r["reference"].startswith("CMP-")
    T.log_crm_event(sid, "HUMAN_ESCALATION", "Complaint needs sales rep follow-up")
    assert events(sid, "COMPLAINT") and events(sid, "HUMAN_ESCALATION")


def test_cs07_box_vs_piece(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    assert T.update_cart(sid, "add", "P001", 2, "box")["error"] == "UNIT_CLARIFICATION_NEEDED"
    assert state.get(sid)["cart"] == {}
    T.update_cart(sid, "add", "P001", 24)  # retailer clarifies: 24 pieces
    assert place(sid)["order"]["items"][0]["quantity"] == 24


def test_cs08_discount_request(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    T.log_crm_event(sid, "DISCOUNT_INQUIRY", "Asked for extra 5% off")
    T.update_cart(sid, "add", "P001", 5)
    o = place(sid)["order"]
    assert o["total_billing_value_inr"] == 5 * 176  # no discount anywhere in the math
    assert events(sid, "DISCOUNT_INQUIRY")


def test_cs09_not_interested(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    assert T.end_call(sid, "NOT_INTERESTED")["outcome"] == "NOT_INTERESTED"
    assert not orders_for(sid)
    assert T.update_cart(sid, "add", "P001", 1)["error"] == "CALL_ENDED"


def test_cs10_human_request(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    T.log_crm_event(sid, "HUMAN_ESCALATION", "Wants to speak to sales rep", "today 17:00")
    assert events(sid, "HUMAN_ESCALATION")


def test_cs11_ambiguous_quantity(fresh_db):
    # "A few more than last time" has no number, so a correct agent makes no cart call. The backend
    # side: nothing can be finalised until a real quantity exists.
    sid = start(pick("standard")["retailer_id"])
    assert T.finalize_order(sid, True)["error"] == "EMPTY_CART"


def test_cs12_sku_ambiguity(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    assert T.search_sku_and_stock(sid, "Parachute small bottle")["is_ambiguous"]
    r = T.search_sku_and_stock(sid, "Parachute coconut oil 200 ml")
    assert [c["sku_id"] for c in r["candidates"]] == ["P002"]


def test_cs13_stock_constraint(fresh_db):
    p = pick("low_stock")
    sid = start(p["retailer_id"])
    r = T.update_cart(sid, "add", p["sku_id"], p["available"] + 10)
    assert r["error"] == "INSUFFICIENT_STOCK" and r["available_stock"] == p["available"]
    assert events(sid, "LOST_SALES_STOCKOUT")[0]["requested_qty"] == p["available"] + 10
    assert T.update_cart(sid, "add", p["sku_id"], p["available"])["ok"]
    assert T.update_cart(sid, "add", p["sku_id"], 1)["error"] == "INSUFFICIENT_STOCK"  # add can't sneak past
    assert place(sid)["order"]["items"][0]["quantity"] == p["available"]


def test_cs14_cross_sell(fresh_db):
    sid = start(pick("cross_sell_saffola")["retailer_id"])
    cs = T.get_retailer_profile(sid)["cross_sell"]
    assert cs and cs["sku_id"] in ("P006", "P007") and cs["available_stock_units"] > 0
    assert 0 < cs["suggested_qty"] <= cs["available_stock_units"]
    sid2 = start(pick("no_cross_sell")["retailer_id"])
    assert T.get_retailer_profile(sid2)["cross_sell"] is None


def test_cs15_wrong_person(fresh_db):
    sid = start(pick("standard")["retailer_id"], verify=False)
    T.verify_retailer(sid, False)
    assert T.get_retailer_profile(sid)["error"] == "IDENTITY_NOT_VERIFIED"
    T.end_call(sid, "OTHER")
    s = state.get(sid)
    assert s["identity_verified"] == state.WRONG_PERSON and s["outcome"] == "WRONG_PERSON"
    assert not orders_for(sid)


def test_cs16_do_not_call(fresh_db):
    rid = pick("standard")["retailer_id"]
    sid = start(rid)
    T.update_cart(sid, "add", "P001", 2)
    r = T.log_crm_event(sid, "DNC_REQUEST", "Retailer asked not to be called again")
    assert r["do_not_call_flag_updated"]
    assert db.query_one("SELECT Do_Not_Call_Flag f FROM Retailer_Preferences WHERE Retailer_ID=?", (rid,))["f"] == "Yes"
    assert T.finalize_order(sid, True)["error"] == "CALL_CLOSED_DNC"
    assert rid not in {r["retailer_id"] for r in T.get_callable_retailers(limit=1000)}
    assert T.open_session(rid)["error"] == "DO_NOT_CALL"


def test_cs16_unverified_person_cannot_opt_shop_out(fresh_db):
    rid = pick("standard")["retailer_id"]
    sid = start(rid, verify=False)
    assert T.log_crm_event(sid, "DNC_REQUEST", "Person said don't call")["do_not_call_flag_updated"] is False
    assert db.query_one("SELECT Do_Not_Call_Flag f FROM Retailer_Preferences WHERE Retailer_ID=?", (rid,))["f"] == "No"


def test_cs17_summary_correction(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    T.update_cart(sid, "add", "P001", 10)
    T.update_cart(sid, "add", "P002", 8)
    T.read_back_order(sid)
    user_says(sid)  # "No, 200 ml should be 5, and drop nothing else"
    T.update_cart(sid, "set", "P002", 5)
    assert T.finalize_order(sid, True)["error"] == "READBACK_REQUIRED"  # must repeat the summary
    o = place(sid)["order"]
    assert {i["sku_id"]: i["quantity"] for i in o["items"]} == {"P001": 10, "P002": 5}


def test_cs18_unclear_speech(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    user_says(sid, low_confidence=True)
    assert T.update_cart(sid, "add", "P001", 10)["error"] == "LOW_CONFIDENCE_TURN"
    user_says(sid)  # retailer repeats clearly
    assert T.update_cart(sid, "add", "P001", 10)["ok"]


def test_cs19_market_insight(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    T.log_crm_event(sid, "MARKET_INSIGHT", "Competitor coconut oil running buy-2-get-1 in area")
    T.end_call(sid, "NO_ORDER_INSIGHT_CAPTURED")
    assert events(sid, "MARKET_INSIGHT") and not orders_for(sid)


def test_search_records_lost_demand_without_cart_attempt(fresh_db):
    # The agent may tell the retailer about a shortage straight from search results;
    # the lost sale must still be recorded.
    sid = start(pick("oos_p001")["retailer_id"])
    T.search_sku_and_stock(sid, "Parachute coconut oil 500 ml", requested_qty=10)
    ev = events(sid, "LOST_SALES_STOCKOUT")
    assert len(ev) == 1 and ev[0]["requested_qty"] == 10 and ev[0]["available_qty"] == 0

    p = pick("low_stock")
    sid2 = start(p["retailer_id"])
    T.search_sku_and_stock(sid2, p["sku_id"], requested_qty=p["available"] + 5)
    assert events(sid2, "LOST_SALES_STOCKOUT")[0]["requested_qty"] == p["available"] + 5
    T.search_sku_and_stock(sid2, p["sku_id"], requested_qty=1)  # within stock: nothing new
    assert len(events(sid2, "LOST_SALES_STOCKOUT")) == 1


def test_ambiguous_search_records_nothing(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    T.search_sku_and_stock(sid, "Saffola Gold", requested_qty=500)
    assert not events(sid, "LOST_SALES_STOCKOUT")  # we don't know which SKU they meant yet


# ------------------------------------------------------------- guards added after the --repeat 3 run
def _cart_with_item(sid):
    r = T.search_sku_and_stock(sid, "Parachute Coconut Oil 200 ml")
    sku = r["candidates"][0]["sku_id"]
    assert T.update_cart(sid, "add", sku, 2)["ok"]
    return sku


def test_end_call_refuses_unplaced_cart(fresh_db):
    """CS01 run 1: the agent said 'order confirm ho gaya' and hung up without finalize_order."""
    sid = start(pick("standard")["retailer_id"])
    _cart_with_item(sid)
    r = T.end_call(sid, "ORDER_PLACED")
    assert r["ok"] is False and r["error"] == "ORDER_NOT_PLACED"
    assert state.get(sid)["status"] == "ACTIVE"          # call is still open
    # retailer really did drop the order: explicit discard closes it, and no order is claimed
    r = T.end_call(sid, "NOT_INTERESTED", discard_cart=True)
    assert r["ok"] and r["outcome"] == "NOT_INTERESTED"


def test_end_call_after_finalize_is_fine(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    _cart_with_item(sid)
    T.read_back_order(sid)
    state.begin_user_turn(sid, False)
    assert T.end_call(sid, "ORDER_PLACED")["error"] == "ORDER_NOT_PLACED"
    assert T.finalize_order(sid, True)["ok"]
    assert T.end_call(sid, "OTHER")["outcome"] == "ORDER_PLACED"


def test_search_ignores_pack_size_nobody_said(fresh_db):
    """CS12 run 1: retailer said 'Parachute ki chhoti bottle', the model searched '... 500 ml' itself."""
    sid = start(pick("standard")["retailer_id"])
    state.log_turn(sid, "retailer", "Parachute ki chhoti bottle bhej do, 6 piece")
    r = T.search_sku_and_stock(sid, "Parachute Coconut Oil 500 ml")
    assert r["is_ambiguous"] is True
    assert len({c["sku_id"] for c in r["candidates"]}) > 1
    assert any("pack size" in n for n in r.get("notes", []))


def test_search_keeps_pack_size_the_retailer_said(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    state.log_turn(sid, "retailer", "Parachute 500 ml wali 6 bhej do")
    r = T.search_sku_and_stock(sid, "Parachute Coconut Oil 500 ml")
    assert r["is_ambiguous"] is False and len(r["candidates"]) == 1


def test_search_understands_hindi_script_pack_size(fresh_db):
    sid = start(pick("standard")["retailer_id"])
    state.log_turn(sid, "retailer", "पैराशूट 500 एमएल वाली 6 भेज दो")
    r = T.search_sku_and_stock(sid, "Parachute Coconut Oil 500 ml")
    assert r["is_ambiguous"] is False
