"""Dialogue State Tracking (DST) and response policy for the Coffee Assistant.

How one customer message is processed
-------------------------------------
1. preprocess.normalise()        Rojak shortforms -> standard words (context aware)
2. intent_models.REGISTRY        intent from the algorithm chosen in Settings
3. slots.*                       drink, temperature, sweetness, milk, quantity, budget
4. detect_cues()                 high-precision rule cues (documented below)
5. decide_intent()               combine ML intent + cues + dialogue state
6. policy (_handle_*)            update the order state, query the knowledge base,
                                 choose a reply template and a kiosk UI action
7. nlg.render()                  reply in English, Malay and Chinese

Rule cues are used in three documented situations only:
  a) GUARDS that encode facts the classifier cannot know (a numeric budget such
     as "below RM10" is always a recommendation request; a question about a
     payment METHOD is answered, it never opens the payment page);
  b) FALLBACK when the active model does not contain that intent class at all
     (e.g. a model trained on a dataset without price questions);
  c) FALLBACK when the model is uncertain (confidence < ML_CONFIDENCE_THRESHOLD).

The state is a plain JSON dict so the browser can keep a copy (restoring the
order after a refresh) while the server keeps the authoritative copy per session.
"""

from __future__ import annotations

import copy
import re
import time
import uuid
from typing import Dict, List, Optional, Tuple

from . import config, nlg
from .corrections import suggest_alias, validate_alias
from .intent_models import REGISTRY
from .knowledge_base import KB, SWEETNESS_ORDER
from .preprocess import detect_language, normalise
from .sentiment import analyse_text_sentiment, detect_tone
from .slots import extract_budget, extract_category, extract_quantity, extract_slots

STATUSES = ("IDLE", "GATHERING", "READY", "AWAITING_PAYMENT", "PREPARING", "COMPLETED")

# Training labels -> intents understood by the policy.
CANONICAL = {
    "order_drink": "order_drink", "single_cup_limit": "order_drink", "clarify_order": "availability",
    "modify_order": "modify_order", "health_query": "health_query", "price_query": "price_query",
    "order_confirm": "order_confirm", "cancel_order": "cancel_order", "system_reset": "cancel_order",
    "payment_query": "payment_query", "navigate_menu": "navigate_menu", "navigate_payment": "navigate_payment",
    "review_order": "review_order", "navigate_home": "navigate_home", "out_of_scope": "out_of_scope",
    "recommend": "recommend", "greet": "greet", "thanks": "thanks", "availability": "availability",
}

# --------------------------------------------------------------------------- cues
_Q = r"(?:\?|？|\b(?:does|do|is|are|any|ada|berapa|how|what|which|can|could|got|contain|contains|mengandungi|ke)\b|吗|么|有没有|多少|几)"
CUE_PATTERNS = {
    "greet": r"^\s*(?:hi+|hello|hey|helo|hai|halo|salam|assalamualaikum|good\s+(?:morning|afternoon|evening)|selamat\s+(?:pagi|petang|malam)|你好|您好|哈喽|嗨)\b",
    "thanks": r"\b(?:thank\s*you|thanks|thx|tq|terima\s+kasih|tqvm)\b|谢谢|多谢|感谢",
    "cancel": r"\b(?:cancel|batal|batalkan|tak\s+jadi|tidak\s+jadi|x\s+jadi|reset|start\s+over|mula\s+semula|forget\s+it|never\s*mind|drop\s+(?:the\s+)?order)\b|取消|不要了|算了|重新开始",
    "confirm": r"^(?:(?:ok(?:ay)?|yes|ya|yup|yep|yeah|sure|boleh|betul|ngam|baik|good|alright|done|ready)[\s,!.]*)+(?:confirm|proceed|process|continue|lah|boss|please|pls)?[\s!.]*$|^\s*(?:confirm|proceed|process|continue|next(?:\s+step)?|place\s+(?:the\s+)?order|go\s+ahead|that'?s\s+(?:all|it)|nothing\s+else|all\s+good|itu\s+(?:sahaja|saja|je)|tu\s+(?:sahaja|saja|je)|sahkan|teruskan|sambung|seterusnya|proses|siap|dah)(?:\s+(?:order|payment|it|please|pls|lah|boss|pesanan))*[\s!.]*$|^(?:好|好的|可以|可以了|好了|没问题|确认|确定|行|继续|下一步|完成|就这些|就这个|就这样|没有了)[\s！!。.]*$",
    "pay_method": r"\b(?:qr|duit\s*now|tng|touch\s*'?n\s*go|e-?wallet|grab\s*pay|boost|shopee\s*pay|credit\s+card|debit\s+card|card|kad|visa|master\s*card|cash|tunai|duit\s+kertas|coins?|syiling|alipay|wechat|paywave|cashless|contactless|online\s+banking)\b|扫码|二维码|现金|刷卡|用卡|银行卡|支付宝|微信|信用卡|硬币",
    "pay_nav": r"\b(?:proceed\s+to\s+(?:payment|checkout|pay)|go\s+to\s+(?:payment|checkout)|check\s*out|checkout|pay\s+now|i\s+(?:want|wanna|would\s+like)\s+to\s+pay|ready\s+to\s+pay|let\s+me\s+pay|make\s+(?:the\s+)?payment|pay\s+(?:by|with|using)\s+(?:qr|duit\s*now|tng|touch\s*'?n\s*go|card|kad|e-?wallet)|(?:use|guna|pakai)\s+(?:qr|duit\s*now|tng|touch\s*'?n\s*go|card|kad)|nak\s+bayar|bayar\s+sekarang|pergi\s+bayar|ke\s+(?:skrin\s+)?pembayaran|buat\s+bayaran|open\s+payment|payment\s+(?:page|screen))\b|^\s*(?:(?:ok(?:ay)?|boleh|ya|yes|jom|let'?s)\s+)?(?:pay|bayar)\s*(?:now|sekarang|lah|please|pls|boss)?\s*$|去付款|我要付款|付款吧|买单|结账|去结账|去支付|扫码付款|刷卡付款",
    "review": r"\b(?:(?:review|check|see|show|view|semak|tengok|lihat|tunjuk|paparkan)\s+(?:my\s+|the\s+)?(?:order|cart|pesanan|troli)|what\s+did\s+i\s+order|my\s+order|order\s+saya|pesanan\s+saya|order\s+summary)\b|我的订单|查看订单|购物车|我点了什么|核对",
    "menu": r"\b(?:menu|drink\s+list|senarai\s+(?:minuman|air)|list\s+of\s+drinks)\b|菜单|饮品列表|酒水单",
    "home": r"\b(?:home|main\s+screen|start\s+screen|laman\s+utama|skrin\s+utama|halaman\s+utama|back\s+to\s+start)\b|首页|主页|返回开始",
    "price": r"\b(?:how\s+much|price|prices|cost|costs|harga|berapa(?:\s+ringgit)?|brp)\b|多少钱|价钱|价格|几块|几钱",
    "recommend": r"\b(?:recommend|recommendation|suggest|suggestion|cadang|cadangan|syor|rekomen|any\s+(?:good|nice)|what\s+(?:should|do\s+you\s+recommend)|apa\s+yang\s+sedap|best\s+seller|popular|sedap)\b|推荐|建议|介绍|什么好喝|有什么|有哪些",
    "caffeine": r"\b(?:caffeine|kafein|decaf)\b|咖啡因",
    "milk_q": r"\b(?:milk|susu|dairy|lactose|laktosa)\b|乳糖|牛奶|含奶|有奶",
    "sugar_q": r"\b(?:sugar|gula|calorie|calories|kalori|kcal|sweet)\b|含糖|糖分|热量|卡路里",
    "gluten": r"\b(?:gluten|celiac|barli|barley)\b|麸质",
    "allergen": r"\b(?:allerg\w*|alergi\w*|alahan|alergen)\b|过敏",
    "ingredients": r"\b(?:ingredients?|bahan|made\s+of|made\s+with|what\s+is\s+in|what'?s\s+in|what\s+goes\s+into|apa\s+dalam|apa\s+ada\s+dalam)\b|成分|材料|用什么做|里面有什么",
    "healthy": r"\b(?:healthy|healthier|sihat|diet|low\s+sugar|less\s+sugar\s+options|rendah\s+gula|low\s+calorie|rendah\s+kalori)\b|健康|低糖|低卡|减肥",
    "lactose_free": r"\b(?:lactose[\s-]*free|dairy[\s-]*free|no\s+milk\s+options|tanpa\s+laktosa|bebas\s+laktosa|lactose\s+intolerant|intoleransi\s+laktosa)\b|无乳糖|不含乳糖|乳糖不耐",
    "modify": r"\b(?:change|tukar|ganti|switch|instead|make\s+it|ubah|actually|replace|jadikan)\b|换成|改成|换|改",
    "status": r"\b(?:how\s+long|is\s+it\s+ready|ready\s+yet|where\s+is\s+my|berapa\s+lama|dah\s+siap|siap\s+ke|lama\s+lagi)\b|好了吗|还要多久|做好了",
    "order_verb": r"\b(?:nak|mau|mahu|want|wanna|give|bagi|order|get\s+me|i'?ll\s+have|i'?d\s+like|can\s+i\s+(?:have|get)|may\s+i\s+have|satu|one|minta|please|pls|make\s+me|buatkan|tolong\s+buat)\b|要|来一杯|给我|一杯",
    "coref": r"\b(?:this|that|it|this\s+one|that\s+one|yang\s+ni|yang\s+ini|yang\s+tu|air\s+ni|minuman\s+ni|cawan\s+ni|my\s+drink)\b|这杯|这个|那杯|这款",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in CUE_PATTERNS.items()}


def detect_cues(raw: str, norm: str) -> Dict[str, bool]:
    text = f"{raw}\n{norm}"
    cues = {k: bool(p.search(text)) for k, p in _COMPILED.items() if k not in ("greet", "confirm", "pay_nav")}
    for k in ("greet", "confirm", "pay_nav"):
        cues[k] = bool(_COMPILED[k].search(raw.strip()) or _COMPILED[k].search(norm.strip()))
    cues["question"] = bool(re.search(_Q, text, re.IGNORECASE))
    return cues


# --------------------------------------------------------------------------- state
def empty_order() -> dict:
    return {"family": None, "family_name": None, "item_id": None, "name": None, "temperature": None,
            "temp_detail": None, "ice_level": None, "sweetness_level": None, "milk_type": None,
            "quantity": 1, "unit_price": None, "total_price": None, "calories": None, "sugars_g": None,
            "caffeine_mg": None, "contains_lactose": None, "options": None, "colour": None}


def new_state() -> dict:
    return {"version": 2, "status": "IDLE", "pending_slot": None, "order": empty_order(), "order_id": None,
            "payment": {"status": "unpaid", "method": None, "paid_at": None},
            "prep": {"started_at": None, "duration_s": config.PREPARATION_SECONDS},
            "last_reco": None, "last_item_id": None, "aliases": {}, "turn": 0}


def now_ms() -> int:
    return int(time.time() * 1000)


def sanitize_state(raw: Optional[dict]) -> dict:
    """Merge a client-supplied state into a clean default state and recompute everything
    that depends on the knowledge base (prices are never trusted from the client)."""
    state = new_state()
    if not isinstance(raw, dict):
        return state
    if raw.get("status") in STATUSES:
        state["status"] = raw["status"]
    if raw.get("pending_slot") in (None, "base_drink", "temperature"):
        state["pending_slot"] = raw.get("pending_slot")
    o = raw.get("order") if isinstance(raw.get("order"), dict) else {}
    order = state["order"]
    if o.get("family") in KB.families:
        order["family"] = o["family"]
    for slot, allowed in (("temperature", ("Hot", "Iced")), ("temp_detail", ("Hot", "Warm")),
                          ("ice_level", ("Normal Ice", "Less Ice", "No Ice")),
                          ("sweetness_level", tuple(SWEETNESS_ORDER)),
                          ("milk_type", ("Condensed Milk", "Evaporated Milk", "None"))):
        if o.get(slot) in allowed:
            order[slot] = o[slot]
    try:
        order["quantity"] = max(1, min(config.MAX_CUPS_PER_ORDER, int(o.get("quantity") or 1)))
    except (TypeError, ValueError):
        order["quantity"] = 1
    if isinstance(raw.get("order_id"), str) and len(raw["order_id"]) <= 40:
        state["order_id"] = raw["order_id"]
    pay = raw.get("payment") if isinstance(raw.get("payment"), dict) else {}
    if pay.get("status") in ("unpaid", "paid"):
        state["payment"]["status"] = pay["status"]
        state["payment"]["method"] = str(pay.get("method") or "")[:30] or None
        state["payment"]["paid_at"] = pay.get("paid_at") if isinstance(pay.get("paid_at"), int) else None
    prep = raw.get("prep") if isinstance(raw.get("prep"), dict) else {}
    if isinstance(prep.get("started_at"), int):
        state["prep"]["started_at"] = prep["started_at"]
    if isinstance(raw.get("last_reco"), dict):
        state["last_reco"] = {k: raw["last_reco"].get(k) for k in
                              ("max_price", "max_inclusive", "min_price", "min_inclusive", "group", "temperature",
                               "lactose_free", "low_sugar")}
    if raw.get("last_item_id") in KB.by_id:
        state["last_item_id"] = raw["last_item_id"]
    if isinstance(raw.get("aliases"), dict):
        state["aliases"] = {str(k)[:40]: str(v)[:60] for k, v in list(raw["aliases"].items())[:20]}
    state["turn"] = int(raw.get("turn") or 0) if str(raw.get("turn") or "0").isdigit() else 0
    refresh_order(state)
    update_status(state)
    return state


def refresh_order(state: dict, priority_slot: Optional[str] = None) -> List[str]:
    """Resolve the order to a real KB item; return slots that had to change."""
    order = state["order"]
    if not order.get("family"):
        state["order"] = {**empty_order(), "quantity": order.get("quantity", 1)}
        return []
    fam = KB.families[order["family"]]
    forced_temp = []
    if len(fam.options["temperature"]) == 1:
        if order.get("temperature") and order["temperature"] != fam.options["temperature"][0]:
            forced_temp = ["temperature"]
        order["temperature"] = fam.options["temperature"][0]
    row, changed = KB.resolve_variant(order["family"], order.get("temperature"), order.get("milk_type"),
                                      order.get("sweetness_level"), state.get("_hint", ""),
                                      priority_slot=priority_slot)
    changed = forced_temp + changed
    if row is None:
        return []
    if order.get("temperature") is None:
        # Price and name are not final until hot/iced is chosen; keep the preview of the default.
        order.update(item_id=None, name=fam.name, unit_price=None, total_price=None)
        order.update(family_name=fam.name, options=fam.options, colour=KB.cup_colour(fam.key),
                     milk_type=order.get("milk_type") or row["milk_type"],
                     sweetness_level=order.get("sweetness_level") or row["sweetness_level"])
        return changed
    order.update(
        family_name=fam.name, item_id=row["drink_id"], name=row["drink_name"],
        temperature=row["temperature"], milk_type=row["milk_type"], sweetness_level=row["sweetness_level"],
        unit_price=round(float(row["price_rm"]), 2),
        total_price=round(float(row["price_rm"]) * order["quantity"], 2),
        calories=None if row["calories"] != row["calories"] else float(row["calories"]),
        sugars_g=None if row["sugars_g"] != row["sugars_g"] else float(row["sugars_g"]),
        caffeine_mg=None if row["caffeine_mg"] != row["caffeine_mg"] else float(row["caffeine_mg"]),
        contains_lactose=bool(row["contains_lactose"]), options=fam.options, colour=KB.cup_colour(fam.key),
    )
    if order["temperature"] == "Iced":
        order["temp_detail"] = None
        order["ice_level"] = order.get("ice_level") or "Normal Ice"
    else:
        order["ice_level"] = None
        order["temp_detail"] = order.get("temp_detail") or "Hot"
    return changed


def update_status(state: dict) -> None:
    order = state["order"]
    if state["payment"]["status"] == "paid":
        started = state["prep"].get("started_at")
        if started and now_ms() - started >= state["prep"]["duration_s"] * 1000:
            state["status"] = "COMPLETED"
        else:
            state["status"] = "PREPARING"
        state["pending_slot"] = None
        return
    if not order.get("family"):
        state["status"] = "IDLE"
    elif not order.get("item_id"):
        state["status"] = "GATHERING"
        state["pending_slot"] = "temperature"
    elif state["status"] != "AWAITING_PAYMENT":
        state["status"] = "READY"
        state["pending_slot"] = None


def is_locked(state: dict) -> bool:
    """Paid orders cannot be modified (preparation state must never be reset by chat)."""
    return state["payment"]["status"] == "paid"


def reset_order(state: dict) -> None:
    aliases, turn, last_item = state.get("aliases", {}), state.get("turn", 0), state.get("last_item_id")
    state.clear()
    state.update(new_state())
    state.update(aliases=aliases, turn=turn, last_item_id=last_item)


# --------------------------------------------------------------------------- helpers
def options_text(order: dict) -> nlg.Text:
    values = []
    if order.get("temperature") == "Hot":
        values.append("Warm" if order.get("temp_detail") == "Warm" else "Hot")
    elif order.get("temperature") == "Iced":
        values.append("Iced")
        if order.get("ice_level") in ("Less Ice", "No Ice"):
            values.append(order["ice_level"])
    values += [order.get("sweetness_level"), order.get("milk_type")]
    return nlg.join_labels(values)


def order_params(order: dict) -> dict:
    return {"qty": order["quantity"], "name": order.get("name") or order.get("family_name") or "",
            "options": options_text(order), "total": nlg.money(order.get("total_price") or 0)}


def _contextual_slot_answer(text: str, pending: Optional[str]) -> Dict[str, str]:
    t = text.strip().lower()
    out: Dict[str, str] = {}
    if re.fullmatch(r"(?:normal|biasa|standard|regular|正常|普通)(?:\s+(?:je|lah|please|pls))?", t):
        out["sweetness_level"] = "Normal"
    if re.fullmatch(r"0|zero|kosong|无糖", t):
        out["sweetness_level"] = "Zero Sugar"
    if pending == "temperature" and re.fullmatch(r"(?:cold|sejuk|冷的|冰的)", t):
        out["temperature"] = "Iced"
    return out


def _mentioned_families(norm: str, raw: str) -> List[str]:
    t = f" {norm} {raw.lower()} "
    found = []
    table = [
        (r"\b(?:ice|iced|hot)?\s*lemon\s*tea\b|\bteh\s*o?\s*(?:ais|ice|peng|panas)?\s*limau\b|\b(?:air\s+|ice\s+|iced\s+|ais\s+|hot\s+|panas\s+)?limau(?:\s+(?:ais|ice|peng|panas|suam))?\b|柠檬茶|檸檬茶|冻柠茶|冰柠茶|热柠茶|柠茶", "teh limau"),
        (r"\b(?:white\s+coffee|kopi\s+putih)\b|白咖啡", "white coffee"),
        (r"\b(?:americano|american\s+coffee|amerikano)\b|美式(?:咖啡)?", "americano"),
        (r"\bneslo\b|雀巢美禄|美禄咖啡", "neslo"),
        (r"\b(?:cham|yuan\s*yang)\b|鸳鸯|鴛鴦", "cham"),
        (r"\b(?:milo|tak\s*kiu|tut\s*kiu)\b|美禄|美祿", "milo"),
    ]
    for pat, key in table:
        if re.search(pat, t):
            found.append(key)
            t = re.sub(pat, " ", t)
    if re.search(r"\b(?:kopi|coffee)\b|咖啡", t):
        found.append("kopi")
    if re.search(r"\b(?:teh|tea)\b|奶茶|茶", t):
        found.append("teh")
    return found


# --------------------------------------------------------------------------- analysis
def analyse(utterance: str, state: dict, algorithm: Optional[str]) -> dict:
    norm, applied = normalise(utterance, state.get("aliases"))
    slots = extract_slots(utterance)
    for k, v in extract_slots(norm).items():
        slots.setdefault(k, v)
    slots.update({k: v for k, v in _contextual_slot_answer(norm, state.get("pending_slot")).items() if k not in slots})
    family = KB.find_family_in_text(norm, utterance) or KB.family_from_base(slots.get("base_drink"))
    exact_item = KB.item_by_name(norm)
    if exact_item and (not family or exact_item["family"] == family):
        family = exact_item["family"]
        for slot in ("temperature", "milk_type", "sweetness_level"):
            slots.setdefault(slot, exact_item[slot])
    else:
        exact_item = None
    pred = REGISTRY.predict(utterance, algorithm, state.get("aliases"))
    model_classes = set()
    if pred["algorithm"]:
        model_classes = {CANONICAL.get(c, c) for c in REGISTRY.models[pred["algorithm"]]["classes"]}
    return {
        "raw": utterance, "norm": norm, "normalisation": applied, "slots": slots, "family": family,
        "families": _mentioned_families(norm, utterance), "exact_item": exact_item,
        "quantity": extract_quantity(utterance) or extract_quantity(norm),
        "budget": extract_budget(utterance) or extract_budget(norm),
        "category": extract_category(utterance) or extract_category(norm),
        "language": detect_language(utterance), "tone": detect_tone(utterance),
        "sentiment": analyse_text_sentiment(utterance), "cues": detect_cues(utterance, norm),
        "ml": pred, "model_classes": model_classes,
    }


def _extract_payment_method(raw: str, norm: str) -> Optional[str]:
    t = f"{raw} {norm}".lower()
    if re.search(r"\b(?:duit\s*now|qr)\b|扫码|二维码", t):
        return "duitnow_qr"
    if re.search(r"\b(?:tng|touch\s*'?n\s*go|e-?wallet|grab\s*pay|boost|shopee\s*pay)\b|电子钱包|支付宝|微信", t):
        return "tng_ewallet"
    if re.search(r"\b(?:credit\s+card|debit\s+card|card|kad|visa|master\s*card|paywave|contactless)\b|刷卡|信用卡|银行卡|用卡", t):
        return "card"
    return None


def decide_intent(a: dict, state: dict) -> Tuple[str, str]:
    """Return (intent, source) where source is 'guard', 'ml', 'rule' or 'context'."""
    cues, slots, ml = a["cues"], a["slots"], a["ml"]
    has_drink = bool(a["family"])
    has_attr = any(k in slots for k in ("temperature", "sweetness_level", "milk_type", "ice_level"))
    ml_intent = CANONICAL.get(ml["intent"], ml["intent"]) if ml["intent"] else None
    confident = ml_intent is not None and bool(ml.get("confident"))

    # ---- (a) guards -------------------------------------------------------
    if a["budget"].get("max_price") is not None or a["budget"].get("min_price") is not None:
        return "recommend", "guard"
    if cues["pay_method"]:
        method = _extract_payment_method(a["raw"], a["norm"])
        if cues["question"]:
            return "payment_query", "guard"
        if state["status"] == "AWAITING_PAYMENT" and method:
            if cues["confirm"] or re.search(r"\b(?:confirm|pay\s+now|bayar\s+sekarang)\b|确认|确定|结账", a["norm"]):
                return "confirm_payment", "context"
            return "select_payment_method", "context"
        if method and (cues["pay_nav"] or (state["status"] == "READY" and not has_drink and not has_attr)):
            return "navigate_payment", "guard"
        if not cues["pay_nav"]:
            return "payment_query", "guard"
    if state["status"] == "AWAITING_PAYMENT" and (cues["confirm"] or cues["pay_nav"]) and not cues["question"]:
        return "confirm_payment", "context"
    if cues["status"] and state["status"] == "PREPARING":
        return "prep_status", "guard"
    if cues["cancel"] and (has_drink or has_attr) and state["order"].get("family"):
        return "modify_order", "guard"
    if cues["lactose_free"] or (cues["healthy"] and not has_drink):
        return "recommend", "guard"
    # Short answer to the question we just asked ("ais", "panas", "kurang manis").
    if (state.get("pending_slot") and has_attr and len(a["norm"].split()) <= 4
            and not any(cues[k] for k in ("price", "caffeine", "milk_q", "recommend", "cancel", "pay_nav"))):
        return "order_drink", "context"

    # ---- (b)/(c) rule cues used as documented fallback ---------------------
    def rule_intent() -> Optional[str]:
        health = (cues["caffeine"] or cues["gluten"] or cues["allergen"] or cues["ingredients"]
                  or ((cues["milk_q"] or cues["sugar_q"]) and cues["question"]))
        ordered = [
            ("cancel_order", cues["cancel"]),
            ("health_query", health),
            ("price_query", cues["price"]),
            ("recommend", cues["recommend"]),
            ("navigate_payment", cues["pay_nav"]),
            ("order_confirm", cues["confirm"]),
            ("review_order", cues["review"]),
            ("navigate_menu", cues["menu"]),
            ("navigate_home", cues["home"]),
            ("modify_order", cues["modify"] and (has_drink or has_attr or bool(state["order"].get("family")))),
            ("order_drink", has_drink or (has_attr and (state["order"].get("family") or state.get("pending_slot")))),
            ("greet", cues["greet"] and not has_drink),
            ("thanks", cues["thanks"] and not has_drink),
        ]
        for intent, hit in ordered:
            if hit:
                return intent
        return None

    rule = rule_intent()
    # Intents the active model was never trained on are always decided by rules.
    if rule and (rule not in a["model_classes"] or not confident):
        return rule, "rule"
    if a["quantity"] and not has_drink and state["order"].get("family") and not confident:
        return "modify_order", "context"

    no_domain = not (has_drink or has_attr or rule or a["quantity"] or a["category"])
    if no_domain and ml_intent == "out_of_scope":
        return "out_of_scope", "ml"
    # Intents that are about a drink need some drink-related evidence in the sentence.
    if no_domain and ml_intent in ("price_query", "health_query", "order_drink", "modify_order", "availability",
                                   "recommend") and not state.get("pending_slot") and len(a["norm"].split()) >= 3:
        return "out_of_scope", "guard"

    if confident:
        intent = ml_intent
        if intent == "availability" and not cues["question"] and not cues["recommend"]:
            if state["order"].get("family") and has_attr and not has_drink:
                return "modify_order", "context"
            if has_drink and (cues["order_verb"] or a["quantity"] or len(a["norm"].split()) <= 4):
                return "order_drink", "context"
        # Consistency checks between the predicted intent and the extracted entities.
        if intent in ("order_drink", "availability") and not has_drink and not has_attr:
            if rule:
                return rule, "rule"
            intent = "availability" if intent == "availability" else "order_drink"
        if intent == "out_of_scope" and (has_drink or has_attr):
            return ("order_drink" if has_drink else "modify_order"), "context"
        if intent == "cancel_order" and not cues["cancel"] and (has_drink or has_attr):
            return "modify_order", "context"
        if intent == "navigate_payment" and cues["pay_method"] and cues["question"]:
            return "payment_query", "guard"
        if intent in ("order_drink",) and state["order"].get("family") and (cues["modify"] or not has_drink):
            return "modify_order", "context"
        return intent, "ml"

    if rule:
        return rule, "rule"
    if state.get("pending_slot") and (has_attr or has_drink):
        return "order_drink", "context"
    if a["quantity"] and state["order"].get("family"):
        return "modify_order", "context"
    return "fallback", "rule"


# --------------------------------------------------------------------------- policy
class Turn:
    def __init__(self, state: dict, analysis: dict):
        self.state = state
        self.a = analysis
        self.replies: List[nlg.Text] = []
        self.ui_action: Optional[dict] = None

    def say(self, key: str, **params) -> None:
        self.replies.append(nlg.render(key, **params))


def _target_item(t: Turn, allow_order: bool = True) -> Optional[dict]:
    a, st = t.a, t.state
    slots = a["slots"]
    if a["family"]:
        row, _ = KB.resolve_variant(a["family"], slots.get("temperature"), slots.get("milk_type"),
                                    slots.get("sweetness_level"), a["norm"])
        return row
    if a["exact_item"]:
        return a["exact_item"]
    if allow_order and st["order"].get("item_id") and (a["cues"]["coref"] or not st.get("last_item_id")):
        return KB.by_id.get(st["order"]["item_id"])
    if a["cues"]["coref"] and st.get("last_item_id"):
        return KB.by_id.get(st["last_item_id"])
    if allow_order and st["order"].get("item_id"):
        return KB.by_id.get(st["order"]["item_id"])
    return None


def _apply_order_slots(t: Turn, modify: bool) -> None:
    st, a = t.state, t.a
    order = st["order"]
    slots = a["slots"]
    new_family = a["family"]
    if len(set(a["families"])) > 1 and new_family:
        t.say("one_drink_type", name=KB.families[new_family].name)
    if new_family and new_family != order.get("family"):
        keep_temp = order.get("temperature") if modify else None
        keep_ice = order.get("ice_level") if modify else None
        qty = order.get("quantity", 1)
        st["order"] = order = empty_order()
        order.update(family=new_family, quantity=qty)
        fam = KB.families[new_family]
        if keep_temp in fam.options["temperature"]:
            order["temperature"], order["ice_level"] = keep_temp, keep_ice
        if not modify:
            order["quantity"] = 1
    if not order.get("family"):
        return
    for slot in ("temperature", "temp_detail", "ice_level", "sweetness_level", "milk_type"):
        if slot in slots:
            order[slot] = slots[slot]
    if slots.get("ice_level"):
        order["temperature"] = "Iced"
    if a["quantity"]:
        q = int(a["quantity"])
        if q > config.MAX_CUPS_PER_ORDER:
            t.say("qty_capped", max=config.MAX_CUPS_PER_ORDER)
            q = config.MAX_CUPS_PER_ORDER
        order["quantity"] = max(1, q)
    changed = refresh_order(st)
    if st["status"] == "AWAITING_PAYMENT":
        st["status"] = "READY"
    update_status(st)
    if changed:
        t.say("adjusted", family=order["family_name"], slots=nlg.join_labels(changed))
    st["last_item_id"] = order.get("item_id") or st.get("last_item_id")


def _handle_order(t: Turn, modify: bool) -> None:
    st = t.state
    had_order = bool(st["order"].get("family"))
    if not t.a["family"] and not had_order:
        if modify:
            t.say("modify_no_order")
        else:
            st["pending_slot"] = "base_drink"
            t.say("ask_drink")
            t.ui_action = {"type": "show_menu", "group": t.a["category"] or "all", "temperature": t.a["slots"].get("temperature")}
        return
    before = copy.deepcopy(st["order"])
    _apply_order_slots(t, modify)
    order = st["order"]
    if not order.get("item_id"):
        t.say("ask_temperature", name=order["family_name"])
    elif modify or had_order:
        if before == order and modify and not t.a["quantity"]:
            t.say("modify_what")
        else:
            t.say("order_updated", **order_params(order))
    else:
        t.say("order_summary", **order_params(order))
    t.ui_action = {"type": "show_detail"}


def _handle_recommend(t: Turn) -> None:
    a, st = t.a, t.state
    cues = a["cues"]
    flt = {
        "max_price": a["budget"].get("max_price"), "max_inclusive": bool(a["budget"].get("max_inclusive")),
        "min_price": a["budget"].get("min_price"), "min_inclusive": bool(a["budget"].get("min_inclusive")),
        "group": a["category"] or "all", "temperature": a["slots"].get("temperature"),
        "lactose_free": bool(cues["lactose_free"]), "low_sugar": bool(cues["healthy"]),
    }
    items = KB.recommend(**flt)
    st["last_reco"] = flt
    group_label = nlg.LABELS[flt["group"]]
    constraint = nlg.constraint_text(flt, flt["temperature"])
    if items:
        if flt["lactose_free"]:
            t.say("reco_lactose_free")
        elif flt["low_sugar"]:
            t.say("reco_healthy")
        t.say("reco_results", count=len(items), group=group_label, constraint=constraint)
    else:
        pool = KB.recommend(group=flt["group"], temperature=flt["temperature"]) or KB.recommend()
        cheapest = pool[0]
        t.say("reco_none", group=group_label, constraint=constraint, cheapest=cheapest["name"],
              cheapest_price=nlg.money(cheapest["price_rm"]))
    t.ui_action = {"type": "show_recommendations", "filter": flt, "items": items, "page": 1}


def _handle_price(t: Turn) -> None:
    st = t.state
    asks_order = bool(re.search(r"\b(?:my\s+order|total|jumlah|order\s+saya|pesanan\s+saya)\b|总共|合计|我的订单",
                                t.a["raw"].lower()))
    if asks_order and st["order"].get("item_id"):
        t.say("price_current", **order_params(st["order"]))
        return
    if not (t.a["family"] or t.a["exact_item"]) and st["order"].get("item_id") and not t.a["category"]:
        t.say("price_current", **order_params(st["order"]))
        return
    item = _target_item(t, allow_order=t.a["cues"]["coref"])
    if item is None:
        lo, hi = KB.price_range()
        t.say("price_range", min=nlg.money(lo), max=nlg.money(hi))
        return
    st["last_item_id"] = item["drink_id"]
    is_current = st["order"].get("item_id") == item["drink_id"]
    t.say("price_item" if is_current else "price_item_offer", name=item["drink_name"], price=nlg.money(item["price_rm"]))


def _handle_health(t: Turn) -> None:
    a, st = t.a, t.state
    cues = a["cues"]
    item = _target_item(t)
    if item is None:
        t.say("health_need_item")
        return
    st["last_item_id"] = item["drink_id"]
    name = item["drink_name"]
    answered = False
    if cues["caffeine"]:
        answered = True
        if item["caffeine_mg"] != item["caffeine_mg"]:
            t.say("health_missing", field={"en": "caffeine", "ms": "kafein", "zh": "咖啡因"}, name=name)
        elif item["caffeine_mg"] > 0:
            t.say("health_caffeine", name=name, caffeine=int(round(item["caffeine_mg"])))
        else:
            t.say("health_no_caffeine", name=name)
    if cues["milk_q"]:
        answered = True
        if item["milk_type"] == "None" and not item["contains_lactose"]:
            t.say("health_no_milk", name=name)
        else:
            t.say("health_milk", name=name, milk=nlg.label(item["milk_type"] if item["milk_type"] != "None" else "Condensed Milk"))
    if cues["sugar_q"]:
        answered = True
        if item["sugars_g"] != item["sugars_g"] or item["calories"] != item["calories"]:
            t.say("health_missing", field={"en": "sugar/calorie", "ms": "gula/kalori", "zh": "糖分/热量"}, name=name)
        else:
            t.say("health_sugar", name=name, sugar=f"{item['sugars_g']:g}", calories=int(item["calories"]))
    if cues["gluten"]:
        answered = True
        t.say("health_gluten" if item["contains_gluten"] else "health_no_gluten", name=name)
    if cues["allergen"] and not cues["gluten"] and not cues["milk_q"]:
        answered = True
        allergens = item.get("allergens_summary") or None
        if allergens:
            t.say("health_allergen", name=name, allergens=allergens)
        else:
            t.say("health_missing", field={"en": "allergen", "ms": "alergen", "zh": "过敏原"}, name=name)
    if cues["ingredients"]:
        answered = True
        t.say("health_ingredients", name=name, description=KB.describe(item))
    if not answered:
        milk = nlg.label(item["milk_type"])
        t.say("health_full", name=name, calories=int(item["calories"]), sugar=f"{item['sugars_g']:g}",
              caffeine=int(round(item["caffeine_mg"])), milk=milk)


def _handle_availability(t: Turn) -> None:
    """'Ada jual white coffee tak?' / 'Got any neslo?' -> show what we have for that drink."""
    a = t.a
    if a["family"]:
        fam = KB.families[a["family"]]
        flt = {"max_price": None, "max_inclusive": False, "min_price": None, "min_inclusive": False,
               "group": "all", "temperature": a["slots"].get("temperature"), "lactose_free": False, "low_sugar": False}
        items = [c for c in KB.recommend(temperature=flt["temperature"]) if c["family"] == fam.key]
        items = [KB.to_card(r) for r in sorted(fam.rows, key=lambda r: (r["temperature"], r["price_rm"]))
                 if r["sweetness_level"] == "Normal" or len(fam.rows) <= 3] or items
        t.state["last_item_id"] = fam.default_row()["drink_id"]
        t.say("price_item_offer", name=fam.name, price=nlg.money(fam.min_price()))
        t.ui_action = {"type": "show_recommendations", "filter": {**flt, "family": fam.key}, "items": items, "page": 1}
    else:
        _handle_recommend(t)


def _handle_payment_nav(t: Turn, via_confirm: bool) -> None:
    st = t.state
    order = st["order"]
    if is_locked(st):
        t.say("already_paid")
        t.ui_action = {"type": "show_preparation"}
        return
    if not order.get("family"):
        t.say("confirm_nothing" if via_confirm else "payment_need_order")
        return
    if not order.get("item_id"):
        t.say("payment_need_temperature", name=order["family_name"])
        t.ui_action = {"type": "show_detail"}
        return
    st["status"] = "AWAITING_PAYMENT"
    method = _extract_payment_method(t.a["raw"], t.a["norm"])
    if method:
        st["payment"]["method"] = method
        t.say("payment_open", total=nlg.money(order["total_price"]))
        t.say("payment_method_selected", method=nlg.label(method))
        t.ui_action = {"type": "show_payment", "method": method}
    else:
        t.say("payment_open", total=nlg.money(order["total_price"]))
        t.ui_action = {"type": "show_payment"}


def _handle_select_payment_method(t: Turn) -> None:
    st = t.state
    if is_locked(st):
        t.say("already_paid")
        t.ui_action = {"type": "show_preparation"}
        return
    method = _extract_payment_method(t.a["raw"], t.a["norm"]) or st["payment"].get("method") or "duitnow_qr"
    st["payment"]["method"] = method
    t.say("payment_method_selected", method=nlg.label(method))
    t.ui_action = {"type": "show_payment", "method": method}


def _handle_confirm_payment(t: Turn) -> None:
    st = t.state
    order = st["order"]
    if is_locked(st):
        t.say("already_paid")
        t.ui_action = {"type": "show_preparation"}
        return
    if not order.get("item_id"):
        _handle_payment_nav(t, via_confirm=True)
        return
    method = _extract_payment_method(t.a["raw"], t.a["norm"]) or st["payment"].get("method") or "duitnow_qr"
    st["payment"] = {"status": "paid", "method": method, "paid_at": now_ms()}
    st["order_id"] = st.get("order_id") or ("CC-" + time.strftime("%y%m%d") + "-" + uuid.uuid4().hex[:4].upper())
    st["prep"] = {"started_at": now_ms(), "duration_s": config.PREPARATION_SECONDS}
    update_status(st)
    t.say("payment_confirmed", method=nlg.label(method), qty=order["quantity"], name=order["name"])
    t.ui_action = {"type": "show_preparation"}


def _handle_cancel(t: Turn) -> None:
    st = t.state
    if is_locked(st):
        t.say("cancel_too_late" if st["status"] == "PREPARING" else "cancel_nothing")
        return
    if not st["order"].get("family"):
        t.say("cancel_nothing")
        return
    reset_order(st)
    t.say("cancel_done")
    t.ui_action = {"type": "show_home"}


def _handle_teach(t: Turn, slang: str, meaning: str) -> None:
    try:
        k, v = validate_alias(slang, meaning)
    except ValueError as exc:
        reasons = {
            "reserved": {"en": "that word is part of the menu.", "ms": "perkataan itu sebahagian menu.", "zh": "该词是菜单关键词。"},
            "too_long": {"en": "it is too long.", "ms": "ia terlalu panjang.", "zh": "内容太长。"},
        }
        t.say("alias_rejected", reason=reasons.get(str(exc), {"en": "invalid format.", "ms": "format tidak sah.", "zh": "格式无效。"}))
        return
    t.state.setdefault("aliases", {})[k] = v
    if len(t.state["aliases"]) > 20:
        t.state["aliases"].pop(next(iter(t.state["aliases"])))
    suggest_alias(k, v)
    t.say("learned_alias", slang=k, meaning=v)


_TEACH = re.compile(r"^\s*(?:teach|learn|ajar|belajar|教|学习)\s*[:：]?\s*(.+?)\s*(?:=|->|=>|means|maksudnya|bermaksud|是)\s*(.+?)\s*$",
                    re.IGNORECASE)


def handle_message(utterance: str, state: dict, algorithm: Optional[str] = None,
                   nlp_text: Optional[str] = None) -> dict:
    """Process one customer message. `state` is modified in place and returned.

    `utterance` is the customer's raw input (typed text or the speech transcript as recognised); it is
    never rewritten or translated. `nlp_text` is an optional internal copy (speech transcripts with
    phonetic fixes) used for classification and slot extraction instead of the raw text.
    """
    raw_text = (utterance or "").strip()[: config.MAX_UTTERANCE_CHARS]
    utterance = ((nlp_text or "").strip()[: config.MAX_UTTERANCE_CHARS]) or raw_text
    state["turn"] = int(state.get("turn", 0)) + 1
    update_status(state)

    teach = _TEACH.match(raw_text)
    if teach:
        t = Turn(state, {"cues": {}, "ml": {"intent": None}})
        _handle_teach(t, teach.group(1), teach.group(2))
        res = _result(t, "learn_alias", "rule", None)
        res["input"] = {"raw_text": raw_text, "nlp_text": raw_text, "normalized_text": raw_text,
                        "detected_language": None, "predicted_intent": "learn_alias", "extracted_slots": {}}
        return res

    a = analyse(utterance, state, algorithm)
    a["raw_text"] = raw_text
    state["_hint"] = a["norm"]
    t = Turn(state, a)
    if not utterance:
        t.say("fallback")
        return _result(t, "fallback", "rule", a)

    intent, source = decide_intent(a, state)

    # A completed order is finished: any new ordering/browsing request starts a fresh order.
    if state["status"] == "COMPLETED" and intent in ("order_drink", "modify_order", "recommend", "availability",
                                                       "navigate_menu", "price_query"):
        reset_order(state)
        t.say("new_order_started")
        if intent == "modify_order":
            intent = "order_drink"

    if a["tone"] == "Frustrated" or a["sentiment"]["label"] == "negative":
        t.say("sorry_prefix")

    locked = is_locked(state)
    if intent in ("order_drink", "modify_order") and locked:
        t.say("already_paid")
        t.ui_action = {"type": "show_preparation"}
    elif intent == "order_drink":
        _handle_order(t, modify=bool(state["order"].get("family")) and bool(a["cues"]["modify"]))
    elif intent == "modify_order":
        if not (a["family"] or any(k in a["slots"] for k in ("temperature", "sweetness_level", "milk_type", "ice_level"))
                or a["quantity"]):
            t.say("modify_what" if state["order"].get("family") else "modify_no_order")
        else:
            _handle_order(t, modify=True)
    elif intent == "recommend":
        _handle_recommend(t)
    elif intent == "availability":
        _handle_availability(t)
    elif intent == "price_query":
        _handle_price(t)
    elif intent == "health_query":
        _handle_health(t)
    elif intent == "payment_query":
        t.say("payment_methods")
    elif intent == "select_payment_method":
        _handle_select_payment_method(t)
    elif intent == "confirm_payment":
        _handle_confirm_payment(t)
    elif intent == "navigate_payment":
        _handle_payment_nav(t, via_confirm=False)
    elif intent == "order_confirm":
        if state["status"] == "AWAITING_PAYMENT":
            t.say("payment_pending")
        elif state.get("pending_slot") == "temperature" and state["order"].get("family"):
            t.say("ask_temperature", name=state["order"]["family_name"])
        else:
            _handle_payment_nav(t, via_confirm=True)
    elif intent == "cancel_order":
        _handle_cancel(t)
    elif intent == "review_order":
        if state["order"].get("item_id"):
            t.say("review_order", **order_params(state["order"]))
            t.ui_action = {"type": "show_summary"}
        elif state["order"].get("family"):
            t.say("ask_temperature", name=state["order"]["family_name"])
            t.ui_action = {"type": "show_detail"}
        else:
            t.say("review_empty")
    elif intent == "navigate_menu":
        t.say("menu_opened")
        t.ui_action = {"type": "show_menu", "group": a["category"] or "all", "temperature": a["slots"].get("temperature")}
    elif intent == "navigate_home":
        t.say("home")
        if not locked:
            t.ui_action = {"type": "show_home"}
    elif intent == "prep_status":
        t.say("prep_status", name=state["order"].get("name") or "")
    elif intent == "greet":
        t.say("greet")
    elif intent == "thanks":
        t.say("thanks")
    elif intent == "out_of_scope":
        t.say("out_of_scope")
    else:
        t.say("fallback")
    return _result(t, intent, source, a)


def _result(t: Turn, intent: str, source: str, a: Optional[dict]) -> dict:
    t.state.pop("_hint", None)
    reply = nlg.join(*t.replies) if t.replies else nlg.render("fallback")
    debug = None
    if a and "ml" in a and a.get("raw") is not None:
        debug = {
            "raw_text": a.get("raw_text", a["raw"]), "nlp_text": a["raw"],
            "normalised_text": a["norm"], "normalisation_rules": a["normalisation"],
            "ml": {k: a["ml"][k] for k in ("algorithm", "intent", "confidence", "probabilities")},
            "slots": a["slots"], "family": a["family"], "quantity": a["quantity"], "budget": a["budget"],
            "category": a["category"], "language": a["language"], "tone": a["tone"], "sentiment": a["sentiment"],
            "cues": {k: v for k, v in a["cues"].items() if v},
        }
    nlu = None
    if a and a.get("raw") is not None:
        # Separate representations: the raw input is kept for display/correction, the NLP copies
        # are what the classifier and slot extractor actually used.
        nlu = {"raw_text": a.get("raw_text", a["raw"]), "nlp_text": a["raw"], "normalized_text": a["norm"],
               "detected_language": a["language"], "predicted_intent": intent, "extracted_slots": a["slots"]}
    return {
        "reply": reply,
        "input": nlu,
        "intent": intent,
        "intent_source": source,
        "algorithm": (a or {}).get("ml", {}).get("algorithm") if a else None,
        "ui_action": t.ui_action,
        "state": t.state,
        "debug": debug,
        "message_id": uuid.uuid4().hex[:10],
    }


# --------------------------------------------------------------------------- kiosk actions
def apply_action(state: dict, action: str, payload: dict) -> Tuple[dict, List[nlg.Text]]:
    """Touch-screen actions use the same state and KB pricing as the chatbot."""
    notices: List[nlg.Text] = []
    update_status(state)
    locked = is_locked(state)
    if action == "sync":
        refresh_order(state) if not locked else None
        update_status(state)
        return state, notices
    if action == "new_order":
        if state["status"] in ("COMPLETED", "IDLE", "GATHERING", "READY", "AWAITING_PAYMENT"):
            reset_order(state)
        return state, notices
    if locked and action not in ("pay",):
        return state, notices
    order = state["order"]
    priority_slot = None
    if action == "select_item":
        row = KB.by_id.get(str(payload.get("item_id")))
        if row:
            qty = order.get("quantity", 1) if order.get("family") == row["family"] else 1
            state["order"] = order = empty_order()
            order.update(family=row["family"], temperature=row["temperature"], milk_type=row["milk_type"],
                         sweetness_level=row["sweetness_level"], quantity=qty)
            state["last_item_id"] = row["drink_id"]
    elif action == "select_family":
        fam = KB.families.get(str(payload.get("family")))
        if fam:
            temp = payload.get("temperature") if payload.get("temperature") in fam.options["temperature"] else None
            row = fam.default_row(temp)
            state["order"] = order = empty_order()
            order.update(family=fam.key, temperature=row["temperature"], milk_type=row["milk_type"],
                         sweetness_level=row["sweetness_level"])
    elif action == "set":
        slot, value = payload.get("slot"), payload.get("value")
        allowed = {"temperature": ("Hot", "Iced"), "temp_detail": ("Hot", "Warm"),
                   "ice_level": ("Normal Ice", "Less Ice", "No Ice"), "sweetness_level": tuple(SWEETNESS_ORDER),
                   "milk_type": ("Condensed Milk", "Evaporated Milk", "None")}
        if order.get("family") and slot in allowed and value in allowed[slot]:
            order[slot] = value
            priority_slot = slot
    elif action == "set_quantity":
        try:
            order["quantity"] = max(1, min(config.MAX_CUPS_PER_ORDER, int(payload.get("quantity"))))
        except (TypeError, ValueError):
            pass
    elif action == "clear":
        reset_order(state)
        return state, notices
    elif action == "checkout":
        if order.get("item_id"):
            state["status"] = "AWAITING_PAYMENT"
        return state, notices
    elif action == "back_to_order":
        if state["status"] == "AWAITING_PAYMENT":
            state["status"] = "READY"
        return state, notices
    elif action == "pay":
        # Simulated payment confirmation event: the ONLY place preparation starts.
        if locked:
            return state, notices
        if order.get("item_id") and state["status"] == "AWAITING_PAYMENT":
            state["payment"] = {"status": "paid", "method": str(payload.get("method") or "duitnow_qr")[:30],
                                "paid_at": now_ms()}
            state["order_id"] = state.get("order_id") or ("CC-" + time.strftime("%y%m%d") + "-" + uuid.uuid4().hex[:4].upper())
            state["prep"] = {"started_at": now_ms(), "duration_s": config.PREPARATION_SECONDS}
            update_status(state)
        return state, notices
    changed = refresh_order(state, priority_slot=priority_slot)
    if changed and order.get("family_name"):
        notices.append(nlg.render("adjusted", family=state["order"]["family_name"], slots=nlg.join_labels(changed)))
    if state["status"] == "AWAITING_PAYMENT" and action in ("select_item", "select_family", "set", "set_quantity"):
        state["status"] = "READY"
    update_status(state)
    return state, notices
