"""End-to-end functional test of the ChatCoffee chatbot.

Sends 36 unseen sentences (12 English, 12 Malay/Rojak, 12 Chinese/mixed) to /api/chat with each
of the three intent classifiers and compares the final intent and drink slots with the expected values.

Run from the project root:  python evaluation/functional_eval.py
Output: evaluation/functional_test_results.csv
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
import app

client = TestClient(app.app)
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "functional_test_results.csv")
ALGORITHMS = ["naive_bayes", "logistic_regression", "linear_svm"]

# (sentence, language group, expected intent, expected slots)
CASES = [
 ("I want an iced kopi with less sugar", "English", "order_drink", {"base_drink":"Kopi","temperature":"Iced","sweetness_level":"Less Sugar"}),
 ("one hot milo please", "English", "order_drink", {"base_drink":"Milo","temperature":"Hot"}),
 ("how much is a white coffee", "English", "price_query", {"base_drink":"White Coffee"}),
 ("how much caffeine does americano have", "English", "health_query", {"base_drink":"Americano"}),
 ("any drinks below RM4?", "English", "recommend", {}),
 ("can I pay with Touch n Go?", "English", "payment_query", {}),
 ("cancel my order", "English", "cancel_order", {}),
 ("hello there", "English", "greet", {}),
 ("what's the weather tomorrow", "English", "out_of_scope", {}),
 ("show me the menu", "English", "navigate_menu", {}),
 ("I want no sugar teh", "English", "order_drink", {"base_drink":"Teh","sweetness_level":"Zero Sugar"}),
 ("recommend something without caffeine", "English", "recommend", {}),
 ("Boss, nk satu kopi ais krg mns", "Malay / Rojak", "order_drink", {"base_drink":"Kopi","temperature":"Iced","sweetness_level":"Less Sugar"}),
 ("bagi teh o limau peng satu", "Malay / Rojak", "order_drink", {"base_drink":"Teh O Limau","temperature":"Iced"}),
 ("berapa harga milo ais", "Malay / Rojak", "price_query", {"base_drink":"Milo","temperature":"Iced"}),
 ("kopi c kosong panas satu", "Malay / Rojak", "order_drink", {"base_drink":"Kopi","temperature":"Hot","sweetness_level":"Zero Sugar"}),
 ("ada minuman bawah RM5 tak?", "Malay / Rojak", "recommend", {}),
 ("boleh bayar guna QR?", "Malay / Rojak", "payment_query", {}),
 ("tak jadi la, batal order", "Malay / Rojak", "cancel_order", {}),
 ("nak cham peng kurang manis", "Malay / Rojak", "order_drink", {"base_drink":"Cham","temperature":"Iced","sweetness_level":"Less Sugar"}),
 ("neslo panas ada gula berapa?", "Malay / Rojak", "health_query", {"base_drink":"Neslo","temperature":"Hot"}),
 ("champeng siudai", "Malay / Rojak", "order_drink", {"base_drink":"Cham","temperature":"Iced","sweetness_level":"Less Sugar"}),
 ("tolong book hotel esok", "Malay / Rojak", "out_of_scope", {}),
 ("hai boss", "Malay / Rojak", "greet", {}),
 ("我要一杯冰美禄少甜", "Chinese / mixed", "order_drink", {"base_drink":"Milo","temperature":"Iced","sweetness_level":"Less Sugar"}),
 ("白咖啡多少钱", "Chinese / mixed", "price_query", {"base_drink":"White Coffee"}),
 ("有没有RM4以下的饮料", "Chinese / mixed", "recommend", {}),
 ("美式咖啡有多少咖啡因", "Chinese / mixed", "health_query", {"base_drink":"Americano"}),
 ("热的kopi o一杯", "Chinese / mixed", "order_drink", {"base_drink":"Kopi","temperature":"Hot","milk_type":"None"}),
 ("我要一杯teh kurang manis", "Chinese / mixed", "order_drink", {"base_drink":"Teh","sweetness_level":"Less Sugar"}),
 ("可以用QR付款吗", "Chinese / mixed", "payment_query", {}),
 ("取消订单", "Chinese / mixed", "cancel_order", {}),
 ("你好", "Chinese / mixed", "greet", {}),
 ("明天天气怎么样", "Chinese / mixed", "out_of_scope", {}),
 ("冰的milo不要糖", "Chinese / mixed", "order_drink", {"base_drink":"Milo","temperature":"Iced","sweetness_level":"Zero Sugar"}),
 ("给我看菜单", "Chinese / mixed", "navigate_menu", {}),
]
NEEDS_ORDER = {"cancel_order"}  # cancelling needs an existing order


def run_case(algo, i, sentence, expected_intent, expected_slots):
    session = f"{algo}-{i}"
    if expected_intent in NEEDS_ORDER:
        client.post("/api/chat", json={"message": "kopi panas satu", "session_id": session, "ui_lang": "en", "algorithm": algo})
    r = client.post("/api/chat?debug=true", json={"message": sentence, "session_id": session, "ui_lang": "en", "algorithm": algo}).json()
    debug = r.get("debug") or {}
    slots, order = debug.get("slots", {}), r["state"]["order"]
    got = {
        "base_drink": order.get("family_name") or slots.get("base_drink"),
        "temperature": slots.get("temperature") or order.get("temperature"),
        "sweetness_level": slots.get("sweetness_level"),
        "milk_type": slots.get("milk_type") or order.get("milk_type"),
    }
    got_slots = {k: got.get(k) for k in expected_slots}
    slot_hits = sum(got_slots[k] == v for k, v in expected_slots.items())
    return {
        "algorithm": algo, "sentence": sentence, "expected_intent": expected_intent, "chatbot_intent": r["intent"],
        "decision_source": r["intent_source"], "intent_correct": r["intent"] == expected_intent,
        "expected_slots": json.dumps(expected_slots, ensure_ascii=False), "chatbot_slots": json.dumps(got_slots, ensure_ascii=False),
        "slots_correct": slot_hits, "slots_expected": len(expected_slots), "reply_en": r["reply"]["en"],
    }


rows = []
for algo in ALGORITHMS:
    for i, (sentence, lang, expected_intent, expected_slots) in enumerate(CASES):
        rows.append({"language_group": lang, **run_case(algo, i, sentence, expected_intent, expected_slots)})

with open(OUT_PATH, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

for algo in ALGORITHMS:
    part = [r for r in rows if r["algorithm"] == algo]
    intents = sum(r["intent_correct"] for r in part)
    slots_ok, slots_all = sum(r["slots_correct"] for r in part), sum(r["slots_expected"] for r in part)
    print(f"{algo:20s} intent {intents}/{len(part)} ({intents / len(part):.1%})   slots {slots_ok}/{slots_all} ({slots_ok / slots_all:.1%})")
    for r in part:
        if not r["intent_correct"] or r["slots_correct"] < r["slots_expected"]:
            print(f"    {r['sentence']}: expected {r['expected_intent']} {r['expected_slots']}, got {r['chatbot_intent']} {r['chatbot_slots']}")
print("Saved", OUT_PATH)
