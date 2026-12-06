"""Slot / entity extraction (rule-based NER for the coffee-ordering domain).

extract_slots()     drink attributes (ported from the original ChatCoffee extractor)
extract_quantity()  number of cups ("dua kopi", "2 cups", "两杯")
extract_budget()    price constraints ("below RM10", "bawah RM8", "10块以内")
extract_category()  menu group asked about (coffee / tea / malt / any drink)

All extractors work on the RAW utterance (to keep Chinese characters and the
original numbers) and/or on the normalised text produced by preprocess.py.
"""

from __future__ import annotations

import re
from typing import Dict, Optional

from .preprocess import split_kopitiam_compounds

# ---------------------------------------------------------------------------
# 1. Drink attributes (ported from the original app.py extract_slots)
# ---------------------------------------------------------------------------


def extract_slots(text: str) -> Dict[str, str]:
    t_low = split_kopitiam_compounds(text.lower())
    slots: Dict[str, str] = {}

    # Base drinks
    if ("柠檬茶" in text or "檸檬茶" in text or "冻柠茶" in text or "冰柠茶" in text or "热柠茶" in text or "柠茶" in text or
            re.search(r"\b(?:teh\s*o?\s*(?:ais|ice|peng|panas)?\s*limau|teh\s*limau|lemon\s*tea|limau\s*(?:tea|teh)|(?:air\s+|ice\s+|iced\s+|ais\s+|hot\s+|panas\s+)?limau(?:\s+(?:ais|ice|peng|panas|suam))?)\b", t_low)):
        slots["base_drink"] = "Teh O Limau"
        slots["milk_type"] = "None"
    elif "鸳鸯" in text or "鴛鴦" in text or re.search(r"\b(?:cham|yuan\s*yang)\b", t_low):
        slots["base_drink"] = "Cham"
    elif "白咖啡" in text or re.search(r"\b(?:white\s+coffee|kopi\s+putih)\b", t_low):
        slots["base_drink"] = "White Coffee"
    elif "雀巢美禄" in text or "美禄咖啡" in text or re.search(r"\bneslo\b", t_low):
        slots["base_drink"] = "Neslo"
    elif "美禄" in text or "美祿" in text or re.search(r"\b(?:milo|tak\s*kiu|tut\s*kiu)\b", t_low):
        slots["base_drink"] = "Milo"
    elif (re.search(r"美式(?:咖啡)?(?=$|[\s，。！？,.!?]|(?:冰|热|温|少|无|正常|打包))|(?:冰|热|温|冻|冷|来|要|点|杯)美式", text)
          or re.search(r"\b(?:americano|american\s+coffee|amerikano)\b", t_low)):
        slots["base_drink"] = "Americano"
        slots["milk_type"] = "None"
    elif re.search(r"咖啡(?!因)", text) or re.search(r"\b(?:kopi|coffee)\b", t_low):
        slots["base_drink"] = "Kopi"
    elif "奶茶" in text or "茶" in text or re.search(r"\b(?:teh|tea)\b", t_low):
        slots["base_drink"] = "Teh"

    # Temperature / ice / warmth
    has_hot_negation = bool(
        re.search(r"\b(?:(?:tak|tidak|x)\s*(?:mau|mahu|nak)|xnak|xmau|bukan|jangan|don'?t\s+want|do\s+not\s+want|not|no)\s+(?:panas|hot)\b", t_low)
        or any(w in text for w in ["不要热", "不是热", "别热", "不热"])
    )
    has_ice_negation = bool(
        re.search(r"\b(?:bukan\s+(?:ais|ice)|don'?t\s+want\s+(?:ice|iced)|do\s+not\s+want\s+(?:ice|iced)|(?:tak|tidak)\s+(?:mau|mahu)\s+ais)\b", t_low)
        or any(w in text for w in ["不要冰的", "不是冰"])
    )
    has_warm_zh = bool(re.search(r"温的|温饮|温一点|微温|喝温", text)
                       or ("温" in text and not any(w in text for w in ["温度", "室温", "气温", "保温"])))
    t_no_weather = re.sub(
        r"\b(?:hot\s+weather|so\s+hot|too\s+hot|warm\s+weather|cuaca\s+panas|hari\s+panas|panasnya|cold\s+weather|cuaca\s+sejuk)\b",
        " ", t_low,
    )
    text_no_weather = re.sub(r"天气热|好热|天热|好冷|冷天", " ", text)
    if has_hot_negation:
        slots["temperature"] = "Iced"
    elif has_warm_zh or re.search(r"\b(?:suam|warm)\b", t_no_weather):
        slots["temperature"] = "Hot"
        slots["temp_detail"] = "Warm"
    elif "热" in text_no_weather or "熱" in text_no_weather or re.search(r"\b(?:panas|hot)\b", t_no_weather):
        slots["temperature"] = "Hot"
        slots["temp_detail"] = "Hot"
    elif has_ice_negation:
        slots["temperature"] = "Hot"
        slots["temp_detail"] = "Hot"
    elif ("冰" in text_no_weather or "冻" in text_no_weather or "凍" in text_no_weather or "冷" in text_no_weather
          or re.search(r"\bikat\s+tepi\b", t_low)
          or (re.search(r"\b(?:peng|ping|ice|iced|ais|sejuk|dingin|cold)\b", t_no_weather) and not re.search(r"\b(?:price|pricing)\b", t_low))):
        slots["temperature"] = "Iced"

    if ("去冰" in text or "走冰" in text or "无冰" in text or
            re.search(r"\b(?:kosong\s+(?:ais|ice)|tanpa\s+(?:ais|ice)|no\s+(?:ais|ice)|remove\s+(?:the\s+)?(?:ais|ice)|(?:tak|tidak|x)\s*(?:nak|mau)\s*(?:ais|ice)|xnak\s*(?:ais|ice))\b", t_low)):
        slots["temperature"] = "Iced"
        slots["ice_level"] = "No Ice"
    elif ("少冰" in text or "微冰" in text or
          re.search(r"\b(?:kurang\s+(?:ais|ice)|less\s+(?:ais|ice)|(?:sikit|sedikit)\s+(?:ais|ice)|tak\s+nak\s+banyak\s+(?:ais|ice))\b", t_low)):
        slots["temperature"] = "Iced"
        slots["ice_level"] = "Less Ice"
    elif ("正常冰" in text or "普通冰" in text or "多冰" in text or "加冰" in text or
          re.search(r"\b(?:normal\s+(?:ais|ice)|regular\s+(?:ais|ice)|standard\s+(?:ais|ice)|(?:ais|ice)\s+biasa|extra\s+(?:ais|ice)|more\s+(?:ais|ice)|(?:banyak|lebih)\s+(?:ais|ice))\b", t_low)):
        slots["temperature"] = "Iced"
        slots["ice_level"] = "Normal Ice"

    # Sweetness
    if ("无糖" in text or "無糖" in text or "走糖" in text or "不要糖" in text or
            re.search(r"\b(?:kosong|ksg|zero\s+sugar|zero\s+gula|no\s+sugar|no\s+gula|tanpa\s+gula|sugar\s*free|"
                      r"(?:tak|tidak|x)\s*(?:nak|mau)\s*gula|xnak\s+gula|without\s+sugar)\b|\b0\s*(?:%|sugar|gula)", t_low)):
        slots["sweetness_level"] = "Zero Sugar"
    elif ("少糖" in text or "微糖" in text or "少甜" in text or "半糖" in text or
          re.search(r"\b(?:siu dai|siew dai|less sugar|kurang manis|kurang gula|kurang sweet|krg\s+mns|sedikit manis|"
                    r"sedikit gula|sikit manis|sikit gula|half sugar|less sweet|not so sweet|not too sweet)\b|\b(?:50|30|25)\s*%", t_low)):
        slots["sweetness_level"] = "Less Sugar"
    elif ("多糖" in text or "加糖" in text or "多甜" in text or
          re.search(r"\b(?:gah dai|ga dai|kah dai|extra sweet|extra manis|lebih manis|lebih gula|tambah gula|banyak manis|"
                    r"banyak gula|extra sugar|more sugar|sweeter)\b|\b120\s*%", t_low)):
        slots["sweetness_level"] = "Extra Sugar"
    elif ("正常糖" in text or "正常甜" in text or "普通糖" in text or
          re.search(r"\b(?:normal\s+sugar|normal\s+sweet|biasa\s+manis|manis\s+biasa|regular\s+sugar)\b|\b100\s*%", t_low)):
        slots["sweetness_level"] = "Normal"

    # Milk type
    if slots.get("base_drink") in ("Teh O Limau", "Americano"):
        slots["milk_type"] = "None"
    elif ("淡奶" in text or "花奶" in text or
          re.search(r"\b(?:kopi|coffee|teh|tea|cham|neslo|milo)(?:\s+(?:panas|hot|ais|ice|iced|peng|suam))?\s*c\b|"
                    r"\b(?:evaporated|susu sejat|susu cair)\b", t_low)
          or re.match(r"^\s*(?:c|si)\s*$", t_low)):
        slots["milk_type"] = "Evaporated Milk"
    elif ("乌" in text or "黑咖啡" in text or "不加奶" in text or "不要奶" in text or "无奶" in text or
          re.search(r"\b(?:kopi|coffee|teh|tea|cham|milo|neslo|white\s+coffee)(?:\s+(?:panas|hot|ais|ice|iced|peng|suam))?\s*o\b|"
                    r"\b(?:no\s+milk|without\s+milk|tanpa\s+susu|tiada\s+susu|takde\s+susu|black|"
                    r"(?:tak|tidak|x)\s*(?:nak|mau|mahu|payah|perlu|ada|guna|pakai)\s*susu|"
                    r"jangan\s+(?:letak|tambah)\s+susu|xnak\s+susu|dairy\s+free)\b", t_low)
          or re.match(r"^\s*o\s*$", t_low)):
        slots["milk_type"] = "None"
    elif ("炼奶" in text or "炼乳" in text or "拉茶" in text or "加奶" in text or "要奶" in text or
          re.search(r"\b(?:condensed|susu\s+pekat|susu\s+biasa|normal\s+milk|with\s+milk|"
                    r"(?:kopi|coffee|teh|tea|cham|milo|neslo|white\s+coffee)\s+susu|"
                    r"(?:ada|guna|pakai|tambah|letak|nak|campur)\s+susu|"
                    r"(?:add|put|use)\s+milk)\b", t_low)):
        slots["milk_type"] = "Condensed Milk"
    return slots


# ---------------------------------------------------------------------------
# 2. Quantity
# ---------------------------------------------------------------------------
_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "satu": 1, "se": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5, "enam": 6, "tujuh": 7, "lapan": 8, "sembilan": 9, "sepuluh": 10,
    "一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}
_DRINK_WORD = (r"(?:kopi|coffee|coffees|teh|tea|teas|cham|milo|neslo|americano|americanos|white\s+coffee|limau|lemon\s+tea|"
               r"drinks?|minuman|air|lattes?)")
_NUM_TOKEN = r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|satu|dua|tiga|empat|lima|enam|tujuh|lapan|sembilan|sepuluh)"


def _parse_num(tok: str) -> Optional[int]:
    tok = tok.strip().lower()
    if tok.isdigit():
        val = int(tok)
        return val if val >= 1 else None
    return _NUM_WORDS.get(tok)


def extract_quantity(text: str, allow_standalone: bool = False) -> Optional[int]:
    """Return the number of cups requested, or None when no quantity is mentioned."""
    t = text.lower()
    # Remove prices, percentages and nutrition numbers so "RM 2" or "50%" is never read as cups.
    t = re.sub(r"rm\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:ringgit|块|元|令吉|%|percent|kcal|cal|kalori|mg|g\b)", " ", t)
    m = re.search(r"(\d{1,2})\s*(?:x\s*)?(?:cups?|cawan|gelas|杯)", t)
    if m:
        return _parse_num(m.group(1))
    m = re.search(r"([一两二三四五六七八九十])\s*杯", text)
    if m:
        return _NUM_WORDS[m.group(1)]
    m = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|satu|dua|tiga|empat|lima|enam)\s+(?:cups?|cawan|gelas|glass(?:es)?)\b", t)
    if m:
        return _NUM_WORDS[m.group(1)]
    m = re.search(r"\bse(?:cawan|gelas)\b", t)
    if m:
        return 1
    m = re.search(r"\b(?:make\s+it|change\s+(?:it\s+)?to|set\s+(?:quantity\s+)?to|tukar\s+(?:jadi|kepada)|jadikan|qty|quantity|kuantiti)\s+" + _NUM_TOKEN + r"(?!\s*(?:rm|ringgit|%|sugar|gula))\b", t)
    if m:
        return _parse_num(m.group(1))
    m = re.search(r"\b(\d{1,2})\s*(?:x\s*)?" + _DRINK_WORD + r"\b", t)
    if m:
        return _parse_num(m.group(1))
    m = re.search(r"\b(one|two|three|four|five|six|satu|dua|tiga|empat|lima|enam)\s+" + _DRINK_WORD + r"\b", t)
    if m:
        return _NUM_WORDS[m.group(1)]
    m = re.search(_DRINK_WORD + r"[^0-9]{0,25}?\b(satu|dua|tiga|empat|lima|enam)\b", t)
    if m:
        return _NUM_WORDS[m.group(1)]
    if allow_standalone:
        m = re.fullmatch(r"\s*" + _NUM_TOKEN + r"(?:\s+(?:please|pls|je|lah|cups?|cawan|gelas))?\s*[!.]*", t)
        if m:
            return _parse_num(m.group(1))
        m_zh = re.fullmatch(r"\s*([一两二三四五六七八九十])\s*[!。.]*", text.strip())
        if m_zh:
            return _NUM_WORDS[m_zh.group(1)]
    return None


def extract_quantity_delta(text: str) -> Optional[int]:
    """Return a relative cup-count adjustment (+1, -1, etc.) when requested."""
    t = text.lower().strip()
    m = re.search(r"\b(?:add|tambah)\s+(\d{1,2}|one|two|three|satu|dua|tiga)\s+(?:more|lagi)\b", t)
    if m:
        return _parse_num(m.group(1))
    m = re.search(r"\b(\d{1,2}|one|two|satu|dua)\s+(?:more|lagi)(?:\s+(?:cups?|cawan|gelas))?\b", t)
    if m:
        return _parse_num(m.group(1))
    m = re.search(r"\b(?:add\s+another(?:\s+cup)?|another\s+one|tambah\s+lagi|lagi\s+satu)\b", t)
    if m:
        return 1
    m_zh = re.search(r"(?:加|再来)\s*(\d{1,2}|[一两二三])\s*杯", text)
    if m_zh:
        return _parse_num(m_zh.group(1))
    m = re.search(r"\b(?:remove|minus|kurang(?:kan)?|less)\s+(\d{1,2}|one|two|satu|dua)\s*(?:cups?|cawan|gelas)\b|\b(?:minus|kurang(?:kan)?)\s+(\d{1,2}|one|two|satu|dua)\b", t)
    if m:
        val = _parse_num(m.group(1) or m.group(2))
        return -val if val else None
    m_zh = re.search(r"(?:减|少)\s*(\d{1,2}|[一两二三])\s*杯", text)
    if m_zh:
        val = _parse_num(m_zh.group(1))
        return -val if val else None
    return None


# ---------------------------------------------------------------------------
# 3. Budget / price constraint
# ---------------------------------------------------------------------------
_ZH_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_NUMBER = r"(\d+(?:\.\d{1,2})?)"
_PRICE = r"(?:rm\s*" + _NUMBER + r"|" + _NUMBER + r"\s*(?:ringgit|rm|块钱?|元|令吉))"
_PRICE_LOOSE = r"(?:rm\s*)?" + _NUMBER + r"(?:\s*(?:ringgit|rm|块钱?|元|令吉))?"

_STRICT_MAX = (r"(?:below|under|less\s+than|cheaper\s+than|lower\s+than|bawah|di\s+bawah|kurang\s+dari(?:pada)?|"
               r"lebih\s+murah\s+dari(?:pada)?|murah\s+dari|tak\s+sampai|tidak\s+sampai|低于|少于|不到|便宜过|小于)")
_INCL_MAX = (r"(?:within|max(?:imum)?|at\s+most|not\s+more\s+than|no\s+more\s+than|up\s+to|budget(?:\s+is|\s+of)?|"
             r"bajet|maksimum|tak\s+lebih\s+dari(?:pada)?|tidak\s+lebih\s+dari(?:pada)?|不超过|最多|预算)")
_INCL_MAX_AFTER = r"(?:and\s+below|or\s+less|or\s+below|ke\s+bawah|dan\s+ke\s+bawah|以内|以下|之内)"
_STRICT_MIN = r"(?:above|over|more\s+than|atas|lebih\s+dari(?:pada)?|高于|超过|多于)"


def _to_float(*groups: Optional[str]) -> Optional[float]:
    for g in groups:
        if g:
            try:
                return float(g)
            except ValueError:
                return None
    return None


def _zh_to_arabic(text: str) -> str:
    """Convert simple Chinese money numbers (十块, 八块, 五元) to digits."""
    def repl(m: re.Match) -> str:
        s = m.group(1)
        if s == "十":
            val = 10
        elif s.startswith("十"):
            val = 10 + _ZH_DIGITS.get(s[1], 0)
        elif s.endswith("十"):
            val = _ZH_DIGITS.get(s[0], 0) * 10
        elif "十" in s:
            a, b = s.split("十")
            val = _ZH_DIGITS.get(a, 0) * 10 + _ZH_DIGITS.get(b, 0)
        else:
            val = _ZH_DIGITS.get(s, 0)
        return f"{val}{m.group(2)}"
    return re.sub(r"([一二两三四五六七八九十]{1,3})\s*(块|元|令吉)", repl, text)


def extract_budget(text: str) -> Dict[str, object]:
    """Find price constraints. Keys: max_price, max_inclusive, min_price, min_inclusive.

    "below / under / bawah / 低于 RM10"           -> max 10, strictly below
    "within / max / up to / RM10 and below / 以内" -> max 10, inclusive
    "above / more than / atas RM5"                -> min 5, strictly above
    """
    t = _zh_to_arabic(text.lower())
    result: Dict[str, object] = {}

    m = re.search(_STRICT_MAX + r"\s*" + _PRICE_LOOSE, t)
    if m:
        result.update(max_price=_to_float(m.group(1)), max_inclusive=False)
    else:
        m = re.search(_INCL_MAX + r"\s*" + _PRICE_LOOSE, t) or re.search(_PRICE + r"\s*" + _INCL_MAX_AFTER, t)
        if m:
            result.update(max_price=_to_float(*m.groups()), max_inclusive=True)
        else:
            # Chinese order: "10块以下" handled above; "低于10" without currency handled by loose pattern.
            m = re.search(_PRICE_LOOSE + r"\s*" + _INCL_MAX_AFTER, t)
            if m and re.search(r"rm|ringgit|块|元|令吉", t):
                result.update(max_price=_to_float(m.group(1)), max_inclusive=True)

    m = re.search(_STRICT_MIN + r"\s*" + _PRICE_LOOSE, t)
    if m and re.search(r"rm|ringgit|块|元|令吉|price|harga|价", t):
        result.update(min_price=_to_float(m.group(1)), min_inclusive=False)

    # A bare "below 10" with no currency is accepted only when the sentence is about price/drinks.
    if "max_price" in result and not re.search(r"rm|ringgit|块|元|令吉|price|harga|cheap|murah|budget|bajet|价|钱|"
                                                r"kopi|coffee|teh|tea|drink|minuman|air|咖啡|茶|喝", t):
        result.pop("max_price")
        result.pop("max_inclusive", None)
    if result.get("max_price") is not None and result["max_price"] <= 0:
        return {}
    return result


# ---------------------------------------------------------------------------
# 4. Menu category asked about
# ---------------------------------------------------------------------------
def extract_category(text: str) -> Optional[str]:
    t = text.lower()
    if re.search(r"\b(?:milo|malt|chocolate|coklat|neslo)\b", t) or "美禄" in text or "巧克力" in text:
        return "malt"
    if re.search(r"\b(?:tea|teas|teh|limau)\b", t) or ("茶" in text and not re.search(r"咖啡(?!因)", text)):
        return "tea"
    if re.search(r"\b(?:coffee|coffees|cofee|coffe|kopi|americano|amerikano|espresso|expresso)\b", t) or re.search(r"咖啡(?!因)", text):
        return "coffee"
    return None


def extract_temperature_preference(slots: Dict[str, str]) -> Optional[str]:
    return slots.get("temperature")
