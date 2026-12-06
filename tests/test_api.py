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
    assert len(res["rejected"]) == 1 and res["rejected"][0]["track"] == "zh"

    empty = speech.select_best_track([
        ("auto", "Thank you for watching.", None),
        ("ms", "Terima kasih kerana menonton", None),
    ])
    assert empty["status"] == "empty"
