"""API tests with FastAPI's TestClient.  Run:  python -m pytest -q"""
import os
import sys
import time

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as app_module  # noqa: E402
from chatcoffee import config  # noqa: E402

client = TestClient(app_module.app)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PENDING_CORRECTIONS_PATH", str(tmp_path / "pending.jsonl"))
    monkeypatch.setattr(config, "PENDING_ALIASES_PATH", str(tmp_path / "aliases.jsonl"))


def chat(sid, text, **kw):
    r = client.post("/api/chat", json={"message": text, "session_id": sid, **kw})
    assert r.status_code == 200
    return r.json()


def test_index_and_static():
    assert client.get("/").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200


def test_menu_returns_eight_drinks():
    items = client.get("/api/menu").json()["items"]
    assert {i["family_name"] for i in items} == {
        "Kopi", "Teh", "Cham", "Milo", "White Coffee", "Neslo", "Teh O Limau", "Americano",
    }


def test_config_lists_three_algorithms():
    cfg = client.get("/api/config").json()
    assert [a["id"] for a in cfg["algorithms"]] == ["naive_bayes", "logistic_regression", "linear_svm"]


def test_debug_hidden_from_customer_ui():
    assert chat("s-debug", "hi")["debug"] is None
    assert client.post("/api/chat?debug=true", json={"message": "hi", "session_id": "s-d2"}).json()["debug"]


def test_reply_language_follows_ui_but_understands_rojak():
    data = chat("s-lang", "Boss, nak kopi ais kurang manis", ui_lang="en")
    assert data["ui_lang"] == "en" and "Iced Kopi (Less Sugar)" in data["reply"]["en"]


def test_algorithm_choice_changes_backend_inference():
    used = {chat(f"s-algo-{a}", "berapa harga teh tarik", algorithm=a)["algorithm"]
            for a in ("naive_bayes", "logistic_regression", "linear_svm")}
    assert used == {"naive_bayes", "logistic_regression", "linear_svm"}


def test_recommend_endpoint_strict_budget():
    items = client.get("/api/recommend", params={"max_price": 4}).json()["items"]
    assert items and all(i["price_rm"] < 4 for i in items)


def test_full_order_payment_and_preparation_flow(monkeypatch):
    sid = "s-flow"
    chat(sid, "teh tarik ais satu")
    r = client.post("/api/order", json={"session_id": sid, "action": "pay", "payload": {"method": "card"}}).json()
    assert r["state"]["payment"]["status"] == "unpaid"            # not on the payment screen yet -> no payment
    client.post("/api/order", json={"session_id": sid, "action": "checkout"})
    r = client.post("/api/order", json={"session_id": sid, "action": "pay", "payload": {"method": "card"}}).json()
    st = r["state"]
    assert st["status"] == "PREPARING" and st["prep"]["started_at"] and st["order_id"]
    started = st["prep"]["started_at"]
    # second pay event must not restart preparation
    r2 = client.post("/api/order", json={"session_id": sid, "action": "pay", "payload": {"method": "card"}}).json()
    assert r2["state"]["prep"]["started_at"] == started
    # touch actions cannot modify a paid order
    r3 = client.post("/api/order", json={"session_id": sid, "action": "set", "payload": {"slot": "milk_type", "value": "None"}}).json()
    assert r3["state"]["order"]["milk_type"] == st["order"]["milk_type"]
    # once the simulated time has passed the order is completed and stays completed
    monkeypatch.setattr(config, "PREPARATION_SECONDS", 0)
    app_module._SESSIONS[sid]["prep"]["duration_s"] = 0
    r4 = client.post("/api/order", json={"session_id": sid, "action": "sync"}).json()
    assert r4["state"]["status"] == "COMPLETED"


def test_state_restored_from_client_after_server_restart():
    sid = "s-restore"
    st = chat(sid, "kopi c peng siu dai")["state"]
    app_module._SESSIONS.pop(sid)                                  # simulate restart
    r = client.post("/api/order", json={"session_id": sid, "state": st, "action": "sync"}).json()
    assert r["state"]["order"]["name"] == st["order"]["name"]
    # client-supplied prices are ignored and recomputed from the KB
    st["order"]["unit_price"] = 0.01
    app_module._SESSIONS.pop(sid)
    r = client.post("/api/order", json={"session_id": sid, "state": st, "action": "sync"}).json()
    assert r["state"]["order"]["unit_price"] > 1


def test_correction_requires_consent():
    bad = client.post("/api/corrections", json={"utterance": "kopi beng", "corrected_intent": "order_drink"})
    assert bad.status_code == 400
    ok = client.post("/api/corrections", json={"utterance": "kopi beng call me 0123456789", "corrected_intent": "order_drink",
                                               "consent": True})
    assert ok.status_code == 200
    with open(config.PENDING_CORRECTIONS_PATH, encoding="utf-8") as fh:
        saved = fh.read()
    assert "0123456789" not in saved and "[phone]" in saved     # phone number masked


def test_transcribe_without_key_is_reported(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    from chatcoffee import speech
    monkeypatch.setattr(speech, "_ENV_KEY", "")
    r = client.post("/api/transcribe", files={"file": ("a.webm", b"x" * 2000, "audio/webm")}, data={"engine": "whisper_auto"})
    assert r.status_code == 503 and r.json()["code"] == "no_key"


def test_session_reset_deletes_server_session():
    sid = "s-reset-test"
    chat(sid, "kopi peng satu")
    assert sid in app_module._SESSIONS
    r1 = client.post("/api/session/reset", json={"session_id": sid})
    assert r1.status_code == 200 and r1.json() == {"status": "reset", "existed": True}
    assert sid not in app_module._SESSIONS
    r2 = client.post("/api/session/reset", json={"session_id": sid})
    assert r2.status_code == 200 and r2.json() == {"status": "reset", "existed": False}


def test_voice_input_mode_separates_raw_text_and_nlp_text():
    r_voice = chat("s-voice-raw", "copy oh kosong", input_mode="voice")
    assert r_voice["input"]["raw_text"] == "copy oh kosong"
    assert r_voice["input"]["nlp_text"] == "kopi o kosong"
    assert r_voice["state"]["order"]["family"] == "kopi"
    assert r_voice["state"]["order"]["milk_type"] == "None"
    assert r_voice["state"]["order"]["sweetness_level"] == "Zero Sugar"

    r_typed = chat("s-typed-raw", "copy oh kosong", input_mode="typed")
    assert r_typed["input"]["raw_text"] == "copy oh kosong"
    assert r_typed["input"]["nlp_text"] == "copy oh kosong"


def test_transcribe_ignores_ui_lang(monkeypatch):
    from chatcoffee import speech
    captured = {}

    async def _fake_transcribe(audio, filename, mime, engine):
        captured["engine"] = engine
        return {"status": "success", "text": "kopi ais", "raw_text": "kopi ais", "nlp_text": "kopi ais"}

    monkeypatch.setattr(speech, "transcribe", _fake_transcribe)
    r = client.post("/api/transcribe", files={"file": ("a.webm", b"x" * 2000, "audio/webm")},
                    data={"engine": "whisper_multitrack", "lang": "zh"})
    assert r.status_code == 200 and captured["engine"] == "whisper_multitrack"


def test_speech_select_best_track_penalizes_translations_and_hallucinations():
    from chatcoffee import speech
    res = speech.select_best_track([
        ("auto", "nak kopi ais kurang manis", None),
        ("ms", "nak kopi ais kurang manis", None),
        ("en", "want iced coffee less sweet", None),
        ("zh", "我要冰咖啡少甜", None),
    ])
    assert res["status"] == "success"
    assert res["raw_text"] == "nak kopi ais kurang manis"
    assert {r["track"] for r in res["rejected"]} == {"en", "zh"}

    empty = speech.select_best_track([
        ("auto", "Thank you for watching.", None),
        ("ms", "Terima kasih kerana menonton", None),
    ])
    assert empty["status"] == "empty"


@pytest.mark.parametrize("en_text,ms_text", [
    ("Coffee", "Kopi"),
    ("Receipt", "Resit"),
    ("Card", "Kad"),
    ("Cash", "Tunai"),
    ("Pay", "Bayar"),
    ("Cancel", "Batal"),
    ("I want to pay by card", "Saya nak bayar guna kad"),
    ("Can I pay with QR?", "Boleh saya bayar dengan QR?"),
    ("Can I get a receipt?", "Boleh saya dapatkan resit?"),
    ("Can I have one hot tea without milk?", "Boleh saya minta satu teh panas tanpa susu?"),
    ("How much is white coffee?", "Berapa harga kopi putih?"),
    ("Any drinks below RM 5?", "Ada minuman bawah RM 5?"),
    ("Show me the menu", "Tunjukkan saya menu"),
    ("What is the price of teh tarik?", "Berapa harga teh tarik?"),
])
def test_speech_select_best_track_keeps_english_over_malay_translation(en_text, ms_text):
    from chatcoffee import speech
    res = speech.select_best_track([
        ("auto", en_text, None),
        ("ms", ms_text, None),
        ("en", en_text, None),
        ("zh", "翻译", None),
    ])
    assert res["status"] == "success"
    assert res["raw_text"] == en_text
    assert res["best_track"] in ("auto", "en")


def test_speech_select_best_track_allows_rojak_and_phonetic_rescue():
    from chatcoffee import speech
    rojak = speech.select_best_track([
        ("auto", "I want kopi ais kurang manis", None),
        ("ms", "I want kopi ais kurang manis", None),
        ("en", "I want iced coffee less sweet", None),
        ("zh", "我要冰咖啡少甜", None),
    ])
    assert rojak["status"] == "success"
    assert rojak["raw_text"] == "I want kopi ais kurang manis"

    phonetic_ice = speech.select_best_track([
        ("auto", "kopi ice kurang manis", None),
        ("ms", "kopi ais kurang manis", None),
        ("en", "iced coffee less sweet", None),
    ])
    assert phonetic_ice["status"] == "success"
    assert "kurang manis" in phonetic_ice["raw_text"]
    ms_cand = next(c for c in phonetic_ice["candidates"] if c["track"] == "ms")
    assert ms_cand["note"] is None

    rescue = speech.select_best_track([
        ("auto", "copy oh kosong", None),
        ("ms", "kopi o kosong", None),
        ("en", "black coffee no sugar", None),
    ])
    assert rescue["status"] == "success"
    ms_rescue = next(c for c in rescue["candidates"] if c["track"] == "ms")
    assert ms_rescue["note"] is None


def test_speech_prompt_and_voice_lemon_tea():
    from chatcoffee import speech
    assert not speech.DEFAULT_MULTILINGUAL_PROMPT.startswith("Pesanan Kopitiam")
    for term in ("coffee", "tea", "iced", "hot", "warm", "less sugar", "no sugar", "milk", "no milk", "price", "pay", "card", "QR"):
        assert term in speech.DEFAULT_MULTILINGUAL_PROMPT
    r = chat("s-voice-lemon-tea", "iced lemon tea", input_mode="voice")
    assert r["input"]["nlp_text"] == "iced lemon tea"
    assert r["state"]["order"]["family"] == "teh limau"
    assert r["state"]["order"]["temperature"] == "Iced"


def test_speech_select_best_track_equal_en_ms_tie_priority(monkeypatch):
    from chatcoffee import speech

    monkeypatch.setattr(speech, "score_candidate", lambda text: (5.0, {"fixed_text": text, "slots": {}, "changed": False}))
    res = speech.select_best_track([
        ("auto", "", "HTTP 500"),
        ("en", "coffee", None),
        ("ms", "kopi", None),
    ])
    assert res["status"] == "success"
    assert res["best_track"] == "en"

    # Equal priority means order in results determines tie (no built-in ms > en bias)
    res_ms_first = speech.select_best_track([
        ("auto", "", "HTTP 500"),
        ("ms", "kopi", None),
        ("en", "coffee", None),
    ])
    assert res_ms_first["best_track"] == "ms"


@pytest.mark.parametrize("en_text,ms_text", [
    ("Can I have one hot tea without milk?", "Can I have one hot teh without milk?"),
    ("Can I have one iced coffee less sugar?", "Can I have one iced kopi less sugar?"),
    ("Can I have one iced tea less sugar?", "Can I have one iced teh less sugar?"),
    ("I would like to order one hot coffee without milk", "I would like to order one hot kopi without milk"),
    ("QR", "Boleh bayar QR"),
    ("Coffee", "Saya nak coffee"),
])
def test_speech_select_best_track_prefers_exact_english_over_partial_ms_substitution(en_text, ms_text):
    from chatcoffee import speech

    res = speech.select_best_track([
        ("auto", en_text, None),
        ("ms", ms_text, None),
        ("en", en_text, None),
    ])
    assert res["status"] == "success"
    assert res["best_track"] in ("auto", "en")
    assert res["raw_text"] == en_text


# --- price offer follow-up and iced price (bug reports, Dec 2026) ---------------------------------

@pytest.mark.parametrize("yes", ["yes", "ok", "ya", "好"])
def test_yes_after_price_offer_orders_the_offered_drink(yes):
    sid = f"offer-yes-{yes}"
    chat(sid, "I want hot milo")
    r = chat(sid, "hot coffee price")
    assert "Would you like to order it?" in r["reply"]["en"]
    r = chat(sid, yes)
    assert r["state"]["order"]["name"] == "Hot Kopi"
    assert r["state"]["status"] != "AWAITING_PAYMENT"


def test_yes_after_price_offer_without_an_order():
    chat("offer-empty", "hot coffee price")
    assert chat("offer-empty", "yes")["state"]["order"]["name"] == "Hot Kopi"


def test_no_after_price_offer_keeps_current_order():
    chat("offer-no", "I want hot milo")
    chat("offer-no", "hot coffee price")
    r = chat("offer-no", "no")
    assert r["state"]["order"]["name"] == "Hot Milo"
    assert "stays as Hot Milo" in r["reply"]["en"]


def test_offer_is_only_valid_for_the_next_message():
    chat("offer-once", "I want hot milo")
    chat("offer-once", "hot coffee price")
    chat("offer-once", "nak kurang manis")
    r = chat("offer-once", "ok")
    assert r["state"]["order"]["family"] == "milo"      # the old offer is gone; "ok" now means pay
    assert r["state"]["status"] == "AWAITING_PAYMENT"


@pytest.mark.parametrize("text,name", [
    ("ice milo price", "Iced Milo"), ("iced kopi price", "Iced Kopi"), ("milo peng price", "Iced Milo"),
    ("price of cold milo", "Iced Milo"), ("hot milo price", "Hot Milo"),
])
def test_price_question_keeps_the_temperature(text, name):
    assert chat(f"price-{text}", text)["reply"]["en"].startswith(name)
