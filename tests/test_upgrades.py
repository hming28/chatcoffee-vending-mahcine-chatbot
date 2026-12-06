"""Comprehensive tests for all bug fixes, upgraded ordering flow, and FAQ coverage."""
import math
import os
import re
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as app_module  # noqa: E402
from chatcoffee import config, dialogue, nlg  # noqa: E402
from chatcoffee.knowledge_base import KB  # noqa: E402
from chatcoffee.preprocess import normalise  # noqa: E402
from chatcoffee.slots import extract_quantity, extract_quantity_delta, extract_slots  # noqa: E402

client = TestClient(app_module.app)


@pytest.fixture(autouse=True)
def _isolated_files(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PENDING_CORRECTIONS_PATH", str(tmp_path / "pending.jsonl"))
    monkeypatch.setattr(config, "PENDING_ALIASES_PATH", str(tmp_path / "aliases.jsonl"))


def talk(lines, algorithm=None):
    st = dialogue.new_state()
    out = []
    for line in lines:
        out.append(dialogue.handle_message(line, st, algorithm))
    return st, out


# ------------------------------------------------------------------ 1. Live-test fixes & typos
def test_live_query_1_nak_satu_kopi_paling_mudah():
    st, out = talk(["i nak satu kopi yang paling mudah"])
    r = out[0]
    assert r["intent"] == "order_drink"
    assert st["status"] == "GATHERING"
    assert st["pending_slot"] == "temperature"
    assert st["order"]["family"] == "kopi"
    assert st["order"]["quantity"] == 1
    assert "RM 3.20" in r["reply"]["en"] and "RM 4.00" in r["reply"]["en"]
    assert "Hot or Iced" in r["reply"]["en"]


def test_live_query_2_recommand_suitable_first_try():
    _, out = talk(["recommand sesuatu kopi yang paling suitable for first try people"])
    r = out[0]
    assert r["intent"] == "recommend"
    assert r["ui_action"]["type"] == "show_recommendations"
    items = r["ui_action"]["items"]
    assert items and all("coffee" in it["groups"] for it in items)
    assert "Top picks:" in r["reply"]["en"] and "RM " in r["reply"]["en"]


def test_live_query_3_recommand_any_drink_or_signature():
    _, out = talk(["recommand any drink? or signature?"])
    r = out[0]
    assert r["intent"] == "recommend"
    assert r["ui_action"]["type"] == "show_recommendations"
    items = r["ui_action"]["items"]
    assert len(items) == 8
    assert items[0]["family"] == "kopi"
    assert "signature" in r["reply"]["en"].lower()


@pytest.mark.parametrize("phrase", ["kurang kalori", "less kalori drink"])
def test_live_query_4_and_5_low_calorie(phrase):
    _, out = talk([phrase])
    r = out[0]
    assert r["intent"] == "recommend"
    items = r["ui_action"]["items"]
    assert items
    assert all(it["calories"] is not None and it["calories"] <= 70 for it in items)
    assert items[0]["calories"] <= items[-1]["calories"]


@pytest.mark.parametrize("phrase", ["helathy drink", "healthy drink"])
def test_live_query_6_and_7_healthy_drink_picks_lowest_sugar_calories(phrase):
    _, out = talk([phrase])
    r = out[0]
    assert r["intent"] == "recommend"
    items = r["ui_action"]["items"]
    assert items
    assert all(it["sugars_g"] is not None and it["sugars_g"] <= 8 for it in items)
    # Must prefer 0 g sugar / lowest calorie variants rather than 99 kcal Condensed Milk
    assert all(it["calories"] <= 60 for it in items)
    assert items[0]["sugars_g"] == 0.0


@pytest.mark.parametrize("phrase", ["healthy coffee", "low sugar coffee", "sugar free coffee"])
def test_healthy_or_low_sugar_with_category_routes_to_recommend(phrase):
    st, out = talk([phrase])
    r = out[0]
    assert r["intent"] == "recommend"
    assert st["status"] == "IDLE"
    items = r["ui_action"]["items"]
    assert items and all("coffee" in it["groups"] for it in items)
    assert all(it["sugars_g"] <= 8 for it in items)


def test_milo_no_milk_health_query_reports_dairy_solids_not_condensed_milk():
    _, out = talk(["does hot milo no milk have milk?"])
    r = out[0]
    assert r["intent"] == "health_query"
    en = r["reply"]["en"]
    assert "condensed" in en.lower()
    assert "no added condensed or evaporated milk" in en.lower()
    assert "dairy solids" in en.lower() and "lactose" in en.lower()


def test_preprocess_normalise_untouched_while_dialogue_fixes_domain_typos():
    assert normalise("helathy drink")[0] == "helathy drink"
    st = dialogue.new_state()
    a = dialogue.analyse("recommand signiture expresso with less suger and calori", st, None)
    assert "recommend" in a["norm"]
    assert "signature" in a["norm"]
    assert "espresso" in a["norm"]
    assert "sugar" in a["norm"]
    assert "calorie" in a["norm"]


def test_health_full_handles_nan_values_safely(monkeypatch):
    item = dict(KB.by_id["KC004"])
    item["calories"] = float("nan")
    item["sugars_g"] = float("nan")
    item["caffeine_mg"] = float("nan")
    monkeypatch.setattr(dialogue, "_target_item", lambda t, allow_order=True: item)
    r = dialogue.handle_message("nutrition of hot kopi", dialogue.new_state())
    assert r["intent"] == "health_query"
    assert "—" in r["reply"]["en"]


# ------------------------------------------------------------------ 2. KB filters & modes
def test_kb_strict_lactose_free_excludes_milo_and_neslo_no_milk():
    items = KB.recommend(lactose_free=True)
    fams = {it["family"] for it in items}
    assert "milo" not in fams and "neslo" not in fams
    assert all(not it["contains_lactose"] for it in items)


def test_kb_gluten_free_excludes_milo_and_neslo():
    items = KB.recommend(gluten_free=True)
    fams = {it["family"] for it in items}
    assert "milo" not in fams and "neslo" not in fams
    assert all(not it["contains_gluten"] for it in items)


def test_kb_low_caffeine_prefers_non_coffee_lowest_caffeine():
    items = KB.recommend(low_caffeine=True, reco_mode="low_caffeine")
    assert items[0]["family"] == "milo"
    assert items[0]["caffeine_mg"] == 25.0


# ------------------------------------------------------------------ 3. Slots & Quantities
@pytest.mark.parametrize("text,expected", [
    ("satu kopi", 1),
    ("one coffee", 1),
    ("10 kopi", 10),
    ("make it 3", 3),
    ("tukar jadi 2", 2),
])
def test_expanded_quantities(text, expected):
    assert extract_quantity(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("2", 2),
    ("dua", 2),
    ("3 please", 3),
])
def test_standalone_quantity(text, expected):
    assert extract_quantity(text, allow_standalone=True) == expected
    assert extract_quantity(text, allow_standalone=False) is None


@pytest.mark.parametrize("text,delta", [
    ("add one more", 1),
    ("tambah satu lagi", 1),
    ("加一杯", 1),
    ("remove 1 cup", -1),
    ("kurang satu cawan", -1),
])
def test_quantity_deltas(text, delta):
    assert extract_quantity_delta(text) == delta


def test_expanded_ice_and_malay_milk_slots():
    assert extract_slots("kopi ais normal ice")["ice_level"] == "Normal Ice"
    assert extract_slots("kopi ais biasa")["ice_level"] == "Normal Ice"
    assert extract_slots("冰咖啡正常冰")["ice_level"] == "Normal Ice"
    assert extract_slots("kopi susu panas")["milk_type"] == "Condensed Milk"
    assert extract_slots("kopi ada susu")["milk_type"] == "Condensed Milk"
    assert extract_slots("kopi guna susu")["milk_type"] == "Condensed Milk"
    assert extract_slots("kopi tambah susu")["milk_type"] == "Condensed Milk"
    assert extract_slots("kopi tak ada susu")["milk_type"] == "None"


# ------------------------------------------------------------------ 4. Guided multi-turn ordering flow
def test_guided_multi_turn_ordering_and_explicit_slots():
    st, out = talk([
        "i nak satu kopi yang paling mudah",
        "ais",
        "normal",
        "less sugar",
        "less ice",
        "tambah satu lagi",
        "ok",
    ])
    assert out[0]["intent"] == "order_drink"
    assert out[1]["intent"] == "order_drink"
    assert out[2]["intent"] == "modify_order"
    assert out[3]["intent"] == "modify_order"
    assert out[4]["intent"] == "modify_order"
    assert out[5]["intent"] == "modify_order"
    assert out[6]["intent"] == "order_confirm"
    assert st["status"] == "AWAITING_PAYMENT"
    assert st["order"]["name"] == "Iced Kopi (Less Sugar)"
    assert st["order"]["ice_level"] == "Less Ice"
    assert st["order"]["milk_type"] == "Condensed Milk"
    assert st["order"]["quantity"] == 2
    assert st["order"]["total_price"] == 9.0
    assert "Dairy (Lactose)" in out[1]["reply"]["en"]
    assert "131 kcal" in out[1]["reply"]["en"]


def test_skip_and_keep_advance_or_summarize_without_paying():
    st, out = talk(["kopi peng", "skip", "skip", "skip", "skip", "skip"])
    assert st["status"] == "READY"
    assert st["pending_slot"] == "confirm"
    assert out[-1]["intent"] == "modify_order"
    assert "confirm" in out[-1]["reply"]["en"].lower()


def test_apa_kopi_paling_mudah_without_order_verb_recommends():
    st, out = talk(["apa kopi yang paling mudah?"])
    assert out[0]["intent"] == "recommend"
    assert st["status"] == "IDLE"
    assert all("coffee" in it["groups"] for it in out[0]["ui_action"]["items"])


def test_switching_family_preserves_sweetness_and_compatible_milk():
    st, out = talk(["hot kopi less sugar evaporated milk", "change to teh"])
    assert out[1]["intent"] == "modify_order"
    assert st["order"]["family"] == "teh"
    assert st["order"]["temperature"] == "Hot"
    assert st["order"]["sweetness_level"] == "Less Sugar"
    assert st["order"]["milk_type"] == "Evaporated Milk"


def test_single_cup_rule_when_adding_second_different_drink():
    st, out = talk(["hot kopi", "also add a teh"])
    assert st["order"]["family"] == "kopi"
    assert "one drink type" in out[1]["reply"]["en"]

    st2, out2 = talk(["nak satu kopi ais dan satu teh tarik"])
    assert st2["order"]["family"] == "kopi"
    assert "one type of drink" in out2[0]["reply"]["en"]


def test_mid_order_edits_and_cap():
    st, out = talk(["iced kopi", "remove ice", "make it warm", "10 cups"])
    assert st["order"]["temperature"] == "Hot"
    assert st["order"]["temp_detail"] == "Warm"
    assert st["order"]["quantity"] == config.MAX_CUPS_PER_ORDER
    assert "3 cups" in out[3]["reply"]["en"]


def test_start_over_resets_explicit_and_asked_slots():
    st, out = talk(["iced kopi less sugar", "start over"])
    assert st["status"] == "IDLE"
    assert st["explicit_slots"] == []
    assert st["asked_slots"] == []


# ------------------------------------------------------------------ 5. All 6 customer query categories
@pytest.mark.parametrize("query,expected_family", [
    ("im sleepy, give me something strong", "americano"),
    ("tak suka pahit, recommend something", "milo"),
    ("caffeine free drink for kids", "milo"),
    ("hot weather today", "teh limau"),
    ("cold weather raining", "teh limau"),
])
def test_mood_weather_caffeine_recommendations(query, expected_family):
    _, out = talk([query])
    assert out[0]["intent"] == "recommend"
    items = out[0]["ui_action"]["items"]
    assert items and items[0]["family"] == expected_family


@pytest.mark.parametrize("query,keyword", [
    ("what is cham?", "coffee"),
    ("kopi vs kopi o vs kopi c", "evaporated milk"),
    ("what is siu dai and peng?", "less sugar"),
    ("do you have matcha latte?", "teh"),
    ("can i get oat milk?", "evaporated milk"),
    ("why is iced more expensive?", "0.80"),
    ("how long does it take to brew?", "20 seconds"),
    ("do you provide straw and lid?", "straw"),
    ("where do i collect my drink?", "dispenser"),
    ("can i get a receipt?", "cashless"),
])
def test_faq_comparisons_out_of_menu_and_kiosk(query, keyword):
    _, out = talk([query])
    assert keyword in out[0]["reply"]["en"].lower()


def test_price_superlatives():
    _, cheap = talk(["paling murah"])
    assert cheap[0]["intent"] == "recommend"
    assert cheap[0]["ui_action"]["items"][0]["price_rm"] == 3.2

    _, exp = talk(["most expensive drink?"])
    assert exp[0]["intent"] == "recommend"
    assert exp[0]["ui_action"]["items"][0]["price_rm"] == 5.8


# ------------------------------------------------------------------ 6. API & NLG consistency
def test_api_recommend_new_filters():
    r = client.get("/api/recommend", params={"low_calorie": "true", "group": "coffee"}).json()
    assert r["items"] and all(it["calories"] <= 70 and "coffee" in it["groups"] for it in r["items"])

    r2 = client.get("/api/recommend", params={"gluten_free": "true", "lactose_free": "true"}).json()
    assert r2["items"] and all(not it["contains_gluten"] and not it["contains_lactose"] for it in r2["items"])


def test_api_tts_accepts_long_detailed_replies(monkeypatch):
    from chatcoffee import speech
    async def _fake_synth(text, lang):
        return b"FAKE-MP3", "test-voice"
    monkeypatch.setattr(speech, "synthesize", _fake_synth)
    res = client.post("/api/tts", json={"text": "x" * 900, "lang": "en"})
    assert res.status_code == 200


def test_all_nlg_templates_match_placeholders_across_languages():
    ph = re.compile(r"\{(\w+)\}")
    for key, langs in nlg.T.items():
        assert set(langs) == set(nlg.LANGS), f"Missing lang in template {key}"
        expected = set(ph.findall(langs["en"]))
        for lang in nlg.LANGS:
            assert set(ph.findall(langs[lang])) == expected, f"Placeholder mismatch in {key}.{lang}"


def test_sanitize_state_preserves_explicit_and_asked_slots():
    st, _ = talk(["kopi peng", "less sugar"])
    cloned = dialogue.sanitize_state(st)
    assert set(cloned["explicit_slots"]) == set(st["explicit_slots"])
    assert cloned["pending_slot"] == st["pending_slot"]
    assert cloned["status"] == "READY"


# ------------------------------------------------------------------ 7. Regression & edge-case fixes
@pytest.mark.parametrize("query", [
    "which drink has the lowest caffeine?",
    "low caffeine drink",
    "minuman kurang kafein",
    "低咖啡因饮品",
])
def test_low_and_lowest_caffeine_routes_to_recommend(query):
    _, out = talk([query])
    assert out[0]["intent"] == "recommend"
    items = out[0]["ui_action"]["items"]
    assert items and items[0]["family"] == "milo" and items[0]["caffeine_mg"] == 25.0


def test_lowest_caffeine_during_active_order_still_recommends():
    st, out = talk(["hot kopi", "which drink has the lowest caffeine?"])
    assert out[1]["intent"] == "recommend"
    assert out[1]["ui_action"]["items"][0]["family"] == "milo"
    assert st["order"]["family"] == "kopi"


@pytest.mark.parametrize("query,tag", [
    ("caffeine free coffee", "low-caffeine"),
    ("lactose free milo", "lactose-free"),
])
def test_empty_dietary_reco_includes_constraint_in_reply(query, tag):
    _, out = talk([query])
    assert out[0]["intent"] == "recommend"
    assert out[0]["ui_action"]["items"] == []
    en = out[0]["reply"]["en"].lower()
    assert tag in en and "drinks are." not in en


def test_skip_or_normal_at_temperature_does_not_pollute_explicit_slots():
    st, out = talk(["kopi", "skip"])
    assert st["status"] == "GATHERING"
    assert st["pending_slot"] == "temperature"
    assert "temperature" not in st["explicit_slots"]
    assert "Hot or Iced" in out[1]["reply"]["en"]


def test_switching_iced_to_hot_clears_stale_ice_pending_slot():
    st, out = talk(["kopi", "iced", "condensed milk", "less sugar", "make it hot"])
    assert st["order"]["temperature"] == "Hot"
    assert st["pending_slot"] != "ice_level"
    assert "ice options" not in out[-1]["reply"]["en"].lower()


@pytest.mark.parametrize("query", [
    "why is iced kopi more expensive?",
    "why is kopi c more expensive?",
    "kenapa kopi ais lebih mahal?",
])
def test_surcharge_questions_with_drink_names_do_not_order(query):
    st, out = talk([query])
    assert out[0]["intent"] == "surcharge_query"
    assert st["status"] == "IDLE"
    assert "0.80" in out[0]["reply"]["en"]


def test_cheapest_healthy_drink_ranks_lowest_price_first():
    _, out = talk(["cheapest healthy drink"])
    items = out[0]["ui_action"]["items"]
    assert items and items[0]["price_rm"] == 3.2
    assert items[0]["sugars_g"] <= 8


@pytest.mark.parametrize("query", [
    "recommend me a movie",
    "what is the price of a car?",
    "can i order pizza?",
])
def test_non_kiosk_nouns_route_to_out_of_scope(query):
    _, out = talk([query])
    assert out[0]["intent"] == "out_of_scope"
