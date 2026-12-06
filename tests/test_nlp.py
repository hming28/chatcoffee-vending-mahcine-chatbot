"""Unit tests for the ChatCoffee NLP pipeline.  Run:  python -m pytest -q"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chatcoffee import config, dialogue  # noqa: E402
from chatcoffee.intent_models import REGISTRY  # noqa: E402
from chatcoffee.knowledge_base import KB  # noqa: E402
from chatcoffee.preprocess import detect_language, normalise  # noqa: E402
from chatcoffee.slots import extract_budget, extract_quantity, extract_slots  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_corrections(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PENDING_CORRECTIONS_PATH", str(tmp_path / "pending.jsonl"))
    monkeypatch.setattr(config, "PENDING_ALIASES_PATH", str(tmp_path / "aliases.jsonl"))


def talk(lines, algorithm=None):
    st = dialogue.new_state()
    out = []
    for line in lines:
        out.append(dialogue.handle_message(line, st, algorithm))
    return st, out


# ------------------------------------------------------------------ preprocessing
@pytest.mark.parametrize("text,expected", [
    ("Boss nk kopi ais krg mns", "boss nak kopi ais kurang manis"),
    ("champeng siudai", "cham peng siu dai"),
    ("teh sd satu", "teh siu dai satu"),
])
def test_shortform_normalisation(text, expected):
    assert normalise(text)[0] == expected


def test_ambiguous_tokens_use_context():
    assert normalise("x nak gula")[0].startswith("tidak nak gula")      # Malay sentence -> x = tidak
    assert normalise("2 x kopi please")[0] == "2 x kopi please"         # English/maths -> unchanged
    assert normalise("I need an SD card")[0] == "i need an sd card"     # not about drinks -> unchanged
    assert normalise("hang on a second")[0] == "hang on a second"       # English word kept


def test_sentiment_words_are_not_rewritten():
    # 'sweet', 'cool', 'nice' used to be replaced by Malay words from the sentiment lexicon
    assert normalise("not too sweet, cool")[0] == "not too sweet cool"


def test_decimal_prices_survive_cleaning():
    assert "rm 9.50" in normalise("below RM9.50?")[0]


def test_language_detection_flags_code_switching():
    lang = detect_language("Boss, I want kopi ais kurang manis please")
    assert lang["mixed"] is True
    assert detect_language("我要一杯冰美式")["primary"] == "zh"


# ------------------------------------------------------------------ slots
@pytest.mark.parametrize("text,maximum,inclusive", [
    ("Show me coffee below RM10.", 10.0, False),
    ("Any coffee under RM8?", 8.0, False),
    ("Ada kopi bawah RM10 tak?", 10.0, False),
    ("Recommend drinks cheaper than RM10", 10.0, False),
    ("coffee RM5 and below", 5.0, True),
    ("budget RM6", 6.0, True),
    ("10块以内的茶", 10.0, True),
    ("低于5块的咖啡", 5.0, False),
])
def test_budget_extraction(text, maximum, inclusive):
    b = extract_budget(text)
    assert b["max_price"] == maximum and b["max_inclusive"] is inclusive


def test_kurang_manis_is_not_a_budget():
    assert extract_budget("kopi kurang manis") == {}


@pytest.mark.parametrize("text,qty", [
    ("dua kopi ais", 2), ("2 cups teh tarik", 2), ("我要两杯咖啡", 2), ("3 x kopi please", 3),
    ("teh c satu", 1), ("kopi RM 2 ke?", None),
])
def test_quantity(text, qty):
    assert extract_quantity(text) == qty


def test_slot_extraction_rojak():
    s = extract_slots("kopi o peng kurang manis tanpa ais")
    assert s == {"base_drink": "Kopi", "temperature": "Iced", "ice_level": "No Ice",
                 "sweetness_level": "Less Sugar", "milk_type": "None"}


# ------------------------------------------------------------------ knowledge base
def test_recommendation_is_strictly_below_budget():
    items = KB.recommend(max_price=4.5, group="all")
    assert items and all(i["price_rm"] < 4.5 for i in items)
    # the cheapest drinks cost exactly RM3.20: "below RM3.20" -> none, "RM3.20 or less" -> some
    assert KB.recommend(max_price=3.2) == []
    within = KB.recommend(max_price=3.2, max_inclusive=True)
    assert within and all(i["price_rm"] == 3.2 for i in within)


def test_prices_come_from_kb():
    row = KB.by_name["iced kopi"]
    st, out = talk(["kopi peng satu"])
    assert st["order"]["unit_price"] == row["price_rm"]


def test_unavailable_combination_is_reported():
    st, out = talk(["americano extra sweet hot please"])
    assert st["order"]["sweetness_level"] == "Zero Sugar"  # Americano exists only Zero Sugar in the KB
    assert "not available" in out[0]["reply"]["en"]


# ------------------------------------------------------------------ dialogue
def test_reply_in_all_three_languages():
    _, out = talk(["Boss, nak kopi ais kurang manis"])
    r = out[0]["reply"]
    assert set(r) == {"en", "ms", "zh"} and "Iced Kopi (Less Sugar)" in r["en"] and "少甜" in r["zh"]


def test_price_recommendation_flow():
    _, out = talk(["Show me coffee below RM10."])
    act = out[0]["ui_action"]
    assert out[0]["intent"] == "recommend" and act["type"] == "show_recommendations"
    assert act["items"] and all(i["price_rm"] < 10 for i in act["items"])
    assert all("coffee" in i["groups"] for i in act["items"])


def test_no_result_budget_gives_helpful_message():
    _, out = talk(["Any coffee under RM3?"])
    assert out[0]["ui_action"]["items"] == [] and "cheapest" in out[0]["reply"]["en"]


def test_payment_question_does_not_navigate():
    _, out = talk(["kopi peng satu", "Can I pay by QR?"])
    assert out[1]["intent"] == "payment_query" and out[1]["ui_action"] is None


def test_payment_navigation_respects_order_state():
    _, out = talk(["pay now"])
    assert out[0]["ui_action"] is None                     # nothing ordered yet
    st, out = talk(["kopi peng satu", "pergi bayar"])
    assert out[1]["ui_action"]["type"] == "show_payment" and st["status"] == "AWAITING_PAYMENT"


def test_follow_up_refers_to_current_order():
    st, out = talk(["I want a teh", "ais", "does it have caffeine?", "kurang manis", "dua cawan"])
    assert "50 mg" in out[2]["reply"]["en"]
    assert st["order"]["name"] == "Iced Teh (Less Sugar)" and st["order"]["quantity"] == 2


def test_cancel_and_modify():
    st, out = talk(["kopi o satu panas", "cancel that, give me teh instead"])
    assert st["order"]["family"] == "teh"
    st, out = talk(["kopi o satu panas", "cancel my order"])
    assert st["status"] == "IDLE"


def test_eight_drinks_only_in_kb():
    assert set(KB.families.keys()) == {
        "kopi", "teh", "cham", "milo", "white coffee", "neslo", "teh limau", "americano",
    }


@pytest.mark.parametrize("phrase,expected_family", [
    ("kopi ais", "kopi"),
    ("teh panas", "teh"),
    ("cham peng", "cham"),
    ("milo ais", "milo"),
    ("tak kiu ais", "milo"),
    ("white coffee panas", "white coffee"),
    ("neslo peng", "neslo"),
    ("teh o limau", "teh limau"),
    ("lemon tea", "teh limau"),
    ("iced americano", "americano"),
])
def test_all_eight_drinks_orderable_via_chat(phrase, expected_family):
    st, out = talk([phrase])
    assert st["order"]["family"] == expected_family
    assert "one type of drink" not in out[0]["reply"]["en"]


def test_customise_follow_up_via_chat():
    st, out = talk(["kopi peng", "no milk", "no ice", "less sugar", "2 cups"])
    assert out[1]["intent"] == "modify_order"
    assert st["order"]["milk_type"] == "None"
    assert st["order"]["ice_level"] == "No Ice"
    assert st["order"]["sweetness_level"] == "Less Sugar"
    assert st["order"]["quantity"] == 2


def test_speech_phonetic_fixes_for_eight_drinks():
    from chatcoffee import speech
    assert speech.apply_phonetic_fixes("the o limau panas")[0] == "teh o limau panas"
    assert speech.apply_phonetic_fixes("tea o limo")[0] == "teh o limau"
    assert speech.apply_phonetic_fixes("american coffee")[0] == "americano"
    assert speech.apply_phonetic_fixes("nesslo peng")[0] == "neslo peng"
    assert speech.apply_phonetic_fixes("white copy ais")[0] == "white coffee ais"


def test_chat_payment_proceed_select_method_and_confirm():
    # "process" / "proceed" from READY opens payment
    st, out = talk(["kopi peng satu", "process"])
    assert st["status"] == "AWAITING_PAYMENT"
    assert out[1]["ui_action"]["type"] == "show_payment"

    # Choosing card/tng/duitnow while AWAITING_PAYMENT selects the method instead of payment_query
    r_card = dialogue.handle_message("card", st)
    assert r_card["intent"] == "select_payment_method"
    assert r_card["ui_action"] == {"type": "show_payment", "method": "card"}
    assert st["payment"]["method"] == "card"

    r_tng = dialogue.handle_message("tng", st)
    assert r_tng["ui_action"] == {"type": "show_payment", "method": "tng_ewallet"}

    r_qr = dialogue.handle_message("duitnow", st)
    assert r_qr["ui_action"] == {"type": "show_payment", "method": "duitnow_qr"}

    # Asking a question while AWAITING_PAYMENT still answers payment_query without paying
    r_q = dialogue.handle_message("can I pay by card?", st)
    assert r_q["intent"] == "payment_query" and r_q["ui_action"] is None
    assert st["payment"]["status"] == "unpaid"

    # Confirming while AWAITING_PAYMENT completes simulated payment and starts preparation
    r_ok = dialogue.handle_message("confirm", st)
    assert r_ok["intent"] == "confirm_payment"
    assert st["status"] == "PREPARING" and st["payment"]["status"] == "paid"
    assert r_ok["ui_action"] == {"type": "show_preparation"}


def test_out_of_scope():
    _, out = talk(["tolong book hotel utk esok"])
    assert out[0]["intent"] == "out_of_scope"


def test_session_alias_learning_requires_review_for_global_use():
    st, out = talk(["teach: kopi beng = kopi peng", "kopi beng satu"])
    assert st["order"]["name"] == "Iced Kopi"
    assert os.path.exists(config.PENDING_ALIASES_PATH)      # stored for review, not applied globally
    st2, _ = talk(["kopi beng satu"])                        # new session: not learned
    assert st2["order"]["name"] != "Iced Kopi"


def test_paid_order_cannot_be_changed_by_chat():
    st, _ = talk(["kopi peng satu", "pergi bayar"])
    dialogue.apply_action(st, "pay", {"method": "duitnow_qr"})
    assert st["status"] == "PREPARING"
    r = dialogue.handle_message("tukar jadi teh", st)
    assert st["order"]["family"] == "kopi" and st["status"] == "PREPARING"
    assert "already paid" in r["reply"]["en"]


# ------------------------------------------------------------------ model switching
def test_three_models_loaded():
    assert set(REGISTRY.models) == {"naive_bayes", "logistic_regression", "linear_svm"}


def test_selected_algorithm_is_actually_used():
    text = "boleh tukar jadi teh tarik?"
    preds = {a: REGISTRY.predict(text, a) for a in REGISTRY.models}
    assert {p["algorithm"] for p in preds.values()} == set(REGISTRY.models)
    # different models -> different probability distributions
    assert len({tuple(sorted(p["probabilities"].items())) for p in preds.values()}) == 3


def test_all_product_names_are_normal_non_rojak():
    import re
    rojak_re = re.compile(r"\b(?:peng|siew dai|siu dai|ga dai|gah dai|kah dai|kosong|panas|ais)\b", re.I)
    assert len(KB.rows) == 88
    for r in KB.rows:
        assert not rojak_re.search(r["drink_name"]), f"Rojak modifier found in KB name: {r['drink_name']}"


@pytest.mark.parametrize("rojak_input,expected_name", [
    ("teh ice less sugar", "Iced Teh (Less Sugar)"),
    ("teh ais krng mns", "Iced Teh (Less Sugar)"),
    ("kopi o peng siu dai", "Iced Kopi (No Milk, Less Sugar)"),
    ("kopi kosong panas", "Hot Kopi (No Milk, No Sugar)"),
    ("teh c kosong panas", "Hot Teh (Evaporated Milk, No Sugar)"),
    ("teh o ais limau siu dai", "Iced Teh O Limau (Less Sugar)"),
])
def test_rojak_input_produces_normal_product_name(rojak_input, expected_name):
    st, _ = talk([rojak_input])
    assert st["order"]["name"] == expected_name


def test_itu_sahaja_confirms_to_payment():
    st, out = talk(["teh ice less sugar", "itu sahaja"])
    assert st["status"] == "AWAITING_PAYMENT"
    assert out[1]["intent"] == "order_confirm"
    assert out[1]["ui_action"]["type"] == "show_payment"


def test_ui_click_zero_sugar_on_white_coffee_honours_sweetness():
    st = dialogue.new_state()
    dialogue.apply_action(st, "select_family", {"family": "white coffee", "temperature": "Iced"})
    assert st["order"]["milk_type"] == "Condensed Milk"
    st, _ = dialogue.apply_action(st, "set", {"slot": "sweetness_level", "value": "Zero Sugar"})
    assert st["order"]["sweetness_level"] == "Zero Sugar"
    assert st["order"]["milk_type"] == "None"
    assert st["order"]["name"] == "Iced White Coffee (No Milk, No Sugar)"


@pytest.mark.parametrize("phrase", [
    "kopi pls", "kopi plz", "thx", "tq", "cncl", "cnfrm", "oder",
])
def test_english_texting_abbreviations_not_counted_as_malay(phrase):
    lang = detect_language(phrase)
    assert lang["primary"] != "ms"


def test_language_detection_tie_does_not_arbitrarily_pick_ms():
    tied = detect_language("one kopi ais")
    assert tied["mixed"] is True
    assert tied["counts"]["ms"] == tied["counts"]["en"] == 1
    assert tied["primary"] != "ms"

    rojak = detect_language("Boss, I want kopi ais kurang manis please")
    assert rojak["mixed"] is True
    assert rojak["primary"] != "ms"


def test_phonetic_fixes_protect_english_tea_and_common_phrases():
    from chatcoffee import speech

    for phrase in ("lemon tea", "iced lemon tea", "green tea", "milk tea"):
        fixed, changed = speech.apply_phonetic_fixes(phrase)
        assert fixed == phrase and changed is False
    assert extract_slots(speech.apply_phonetic_fixes("lemon tea")[0])["base_drink"] == "Teh O Limau"

    for phrase in ("they see", "the old", "they all", "the sea", "coffee all", "copy", "a copy of the receipt"):
        fixed, changed = speech.apply_phonetic_fixes(phrase)
        assert fixed == phrase and changed is False

    assert extract_slots(speech.apply_phonetic_fixes("they see")[0]) == {}
    assert extract_slots(speech.apply_phonetic_fixes("the old")[0]) == {}
    assert extract_slots(speech.apply_phonetic_fixes("they all")[0]) == {}
    assert extract_slots(speech.apply_phonetic_fixes("the sea")[0]) == {}
    assert extract_slots(speech.apply_phonetic_fixes("copy")[0]) == {}
    assert "milk_type" not in extract_slots(speech.apply_phonetic_fixes("coffee all")[0])

    assert speech.apply_phonetic_fixes("copy oh kosong")[0] == "kopi o kosong"
    assert speech.apply_phonetic_fixes("copy ais")[0] == "kopi ais"
    assert speech.apply_phonetic_fixes("nak copy")[0] == "nak kopi"


def test_score_candidate_word_boundaries_prevent_false_keyword_matches():
    from chatcoffee import speech

    def matched_patterns(text):
        return [p.pattern for p in speech._LATIN_KEYWORD_PATTERNS if p.search(text)]

    assert matched_patterns("normal") == []
    assert len(matched_patterns("warm")) == 1
    assert len(matched_patterns("confirm")) == 1
    assert len(matched_patterns("takeaway")) == 1
    assert len(matched_patterns("price")) == 1
    assert len(matched_patterns("iced")) == 1
    assert len(matched_patterns("ice")) == 1
    assert len(matched_patterns("RM5")) == 1
    assert len(matched_patterns("RM 5")) == 1

    # "normal" contains "rm" as substring; vocab must be 0 so total score stays < 1.5 (single keyword).
    s_normal, _ = speech.score_candidate("normal")
    assert s_normal < 1.5
