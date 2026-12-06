"""Coffee knowledge base (KB) built on NLP_Datasets/unified_coffee_kb.csv.

Every answer about prices, ingredients, caffeine, sugar, allergens and available
customisations is read from this file. Nothing is invented: when a field is
missing the functions return None and the dialogue says so.

Key ideas
---------
* Family  - a drink "type" shared by its variants. "Kopi O Peng Siew Dai" and
            "Kopi C" both belong to the family "Kopi". Families are derived
            automatically from drink names by removing modifier words.
* Variant - one KB row (fixed temperature, sweetness and milk, fixed price).
* resolve_variant() maps a customer's requested customisation onto the closest
  real KB row and reports which requested options are not available.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd

from . import config

SWEETNESS_ORDER = ["Zero Sugar", "Less Sugar", "Normal", "Extra Sugar"]
MILK_ORDER = ["Condensed Milk", "Evaporated Milk", "None"]
TEMPS = ["Hot", "Iced"]

_MULTI_MODIFIERS = ["siew dai", "siu dai", "ga dai", "gah dai", "kah dai"]
_SINGLE_MODIFIERS = {"o", "c", "peng", "ais", "panas", "hot", "iced", "kosong"}
_SPELLING = {"gao": "gau", "poh": "po", "alia": "halia"}

# Which menu groups a family belongs to ("coffee", "tea", "malt").
_CATEGORY_GROUPS = {
    "Traditional Kopi": {"coffee"},
    "Espresso & Americano": {"coffee"},
    "Traditional Teh": {"tea"},
    "Malt Beverage": {"malt"},
}
_LOCAL_MIX_GROUPS = {"cham": {"coffee", "tea"}, "neslo": {"coffee", "malt"}}

# Cup colours used by the frontend illustration (per family keyword).
_CUP_COLOURS = [
    ("americano", "#2B1A12"), ("white coffee", "#C8A27A"), ("limau", "#C9822B"),
    ("milo", "#7A4A2C"), ("neslo", "#5E3A22"), ("cham", "#8A5A3B"),
    ("teh", "#B5652D"), ("kopi", "#4A2C1D"),
]

# Localised building blocks for descriptions in Malay and Chinese.
_BASE_TEXT = {
    "kopi": ("Kopi tradisional Malaysia", "传统南洋咖啡"),
    "teh": ("Teh hitam tradisional", "传统红茶"),
    "teh limau": ("Teh limau dengan limau kasturi", "柠檬红茶（加酸柑）"),
    "cham": ("Campuran kopi dan teh", "咖啡与茶混合（鸳鸯）"),
    "neslo": ("Campuran Nescafe dan Milo", "雀巢咖啡与美禄混合"),
    "white coffee": ("Kopi putih Ipoh", "怡保白咖啡"),
    "americano": ("Espresso dengan air", "美式咖啡（浓缩咖啡加水）"),
    "milo": ("Minuman malt Milo", "美禄麦芽饮品"),
}
_MILK_TEXT = {
    "Condensed Milk": ("susu pekat manis", "炼奶"),
    "Evaporated Milk": ("susu cair", "淡奶"),
    "None": ("tanpa susu", "无奶"),
}
_SWEET_TEXT = {
    "Normal": ("manis biasa", "正常甜"),
    "Less Sugar": ("kurang manis", "少甜"),
    "Zero Sugar": ("tanpa gula", "无糖"),
    "Extra Sugar": ("lebih manis", "多甜"),
}
_TEMP_TEXT = {"Hot": ("panas", "热饮"), "Iced": ("ais", "冰饮")}


def family_key(name: str) -> str:
    t = re.sub(r"\([^)]*\)", " ", name.lower()).strip()
    for mod in _MULTI_MODIFIERS:
        t = re.sub(rf"\b{mod}\b", " ", t)
    words = [_SPELLING.get(w, w) for w in t.split() if w not in _SINGLE_MODIFIERS]
    key = " ".join(words).strip()
    if key in ("teh limau", "limau"):
        return "teh limau"
    return key or name.lower()


def _family_display(key: str) -> str:
    special = {"teh limau": "Teh O Limau", "americano": "Americano"}
    return special.get(key, " ".join(w.capitalize() for w in key.split()))


def _clean_milk(value: str) -> str:
    v = str(value or "").strip()
    return v if v in MILK_ORDER else "None"


@dataclass
class Family:
    key: str
    name: str
    groups: set
    rows: List[dict] = field(default_factory=list)

    @property
    def options(self) -> Dict[str, List[str]]:
        temps = [t for t in TEMPS if any(r["temperature"] == t for r in self.rows)]
        milks = [m for m in MILK_ORDER if any(r["milk_type"] == m for r in self.rows)]
        sweets = [s for s in SWEETNESS_ORDER if any(r["sweetness_level"] == s for r in self.rows)]
        return {"temperature": temps, "milk_type": milks, "sweetness_level": sweets}

    def min_price(self, temperature: Optional[str] = None) -> float:
        rows = [r for r in self.rows if not temperature or r["temperature"] == temperature] or self.rows
        return min(r["price_rm"] for r in rows)

    def default_row(self, temperature: Optional[str] = None) -> dict:
        rows = [r for r in self.rows if not temperature or r["temperature"] == temperature] or self.rows

        def score(r: dict) -> Tuple[int, int, float]:
            sweet_pen = 0 if r["sweetness_level"] == "Normal" else 1
            milk_pen = MILK_ORDER.index(r["milk_type"])
            return (sweet_pen, milk_pen, r["price_rm"])
        return sorted(rows, key=score)[0]


class KnowledgeBase:
    def __init__(self, path: str = config.KB_PATH):
        df = pd.read_csv(path, keep_default_na=False)
        df["milk_type"] = df["milk_type"].map(_clean_milk)
        if "available" not in df.columns:
            df["available"] = True
        df["available"] = df["available"].astype(str).str.lower().isin(["true", "1", "yes"])
        for col in ("price_rm", "calories", "sugars_g", "caffeine_mg", "total_fat_g", "carbohydrates_g"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        self.df = df
        self.rows: List[dict] = []
        self.by_id: Dict[str, dict] = {}
        self.by_name: Dict[str, dict] = {}
        self.families: Dict[str, Family] = {}
        for rec in df.to_dict("records"):
            if not rec["available"] or pd.isna(rec["price_rm"]):
                continue
            rec["family"] = family_key(rec["drink_name"])
            rec["contains_lactose"] = str(rec.get("contains_lactose", "")).lower() == "true"
            rec["contains_gluten"] = str(rec.get("contains_gluten", "")).lower() == "true"
            self.rows.append(rec)
            self.by_id[rec["drink_id"]] = rec
            self.by_name.setdefault(rec["drink_name"].lower(), rec)
            fam = self.families.get(rec["family"])
            if fam is None:
                groups = set(_CATEGORY_GROUPS.get(rec["category"], set()))
                if rec["category"] == "Local Mix":
                    groups = _LOCAL_MIX_GROUPS.get(rec["family"].split()[0], {"coffee"})
                fam = Family(key=rec["family"], name=_family_display(rec["family"]), groups=groups)
                self.families[rec["family"]] = fam
            fam.rows.append(rec)
        # Family names sorted longest-first for text matching ("teh tarik" before "teh").
        self.family_patterns = sorted(self.families.keys(), key=len, reverse=True)

    # ------------------------------------------------------------------ lookup
    def price_range(self) -> Tuple[float, float]:
        prices = [r["price_rm"] for r in self.rows]
        return min(prices), max(prices)

    def find_family_in_text(self, norm_text: str, raw_text: str = "") -> Optional[str]:
        """Longest family name mentioned in the text, including common aliases."""
        t = f" {norm_text.lower()} "
        aliases = [
            (r"\b(?:ice|iced|hot)?\s*lemon\s*tea\b|\bteh\s*o?\s*(?:ais|ice|peng|panas)?\s*limau\b|\b(?:air\s+|ice\s+|iced\s+|ais\s+|hot\s+|panas\s+)?limau(?:\s+(?:ais|ice|peng|panas|suam))?\b|柠檬茶|檸檬茶|冻柠茶|冰柠茶|热柠茶|柠茶", "teh limau"),
            (r"\b(?:white\s+coffee|kopi\s+putih)\b|白咖啡", "white coffee"),
            (r"\b(?:americano|american\s+coffee|amerikano)\b|美式(?:咖啡)?", "americano"),
            (r"\bneslo\b|雀巢美禄|美禄咖啡", "neslo"),
            (r"\b(?:cham|yuan\s*yang)\b|鸳鸯|鴛鴦", "cham"),
            (r"\b(?:milo|tak\s*kiu|tut\s*kiu)\b|美禄|美祿", "milo"),
        ]
        combined = f"{t} {raw_text}"
        for pattern, key in aliases:
            if key in self.families and re.search(pattern, combined):
                return key
        return None

    def family_from_base(self, base_drink: Optional[str]) -> Optional[str]:
        mapping = {
            "Kopi": "kopi", "Teh": "teh", "Cham": "cham", "Milo": "milo", "Neslo": "neslo",
            "White Coffee": "white coffee", "Teh O Limau": "teh limau", "Americano": "americano",
        }
        key = mapping.get(base_drink or "")
        return key if key in self.families else None

    def item_by_name(self, text: str) -> Optional[dict]:
        """Exact KB drink name inside the text (longest match), e.g. 'Iced Kopi (No Milk, No Sugar)'."""
        clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[(),]", " ", s.lower())).strip()
        low = f" {clean(text)} "
        best = None
        best_len = 0
        for name, row in self.by_name.items():
            # A bare family name ("kopi", "teh") is not a specific variant.
            if family_key(name) == name and len(self.families[row["family"]].rows) > 1:
                continue
            # Do not match "teh" inside "teh o limau".
            if row["family"] == "teh" and "limau" in low:
                continue
            cname = clean(name)
            if f" {cname} " in low and len(cname) > best_len:
                best = row
                best_len = len(cname)
        return best

    # --------------------------------------------------------------- resolving
    def resolve_variant(self, family: str, temperature: Optional[str], milk: Optional[str],
                        sweetness: Optional[str], hint_text: str = "",
                        priority_slot: Optional[str] = None) -> Tuple[Optional[dict], List[str]]:
        """Return the KB row closest to the requested options and the list of
        requested options that had to change because that combination does not exist."""
        fam = self.families.get(family)
        if not fam:
            return None, []
        want = {"temperature": temperature, "milk_type": milk, "sweetness_level": sweetness}
        weights = {"temperature": 100, "milk_type": 10, "sweetness_level": 1}
        if priority_slot in weights:
            weights[priority_slot] = 1000
        hint_low = f" {hint_text.lower()} "
        prefer_no_milk = (not want["milk_type"] and " kosong " in hint_low
                          and not re.search(r"\b(?:c|evaporated|susu cair)\b|淡奶", hint_low))

        def distance(r: dict) -> float:
            d = 0.0
            for slot, w in weights.items():
                if want[slot] and r[slot] != want[slot]:
                    if slot == "sweetness_level":
                        d += w * abs(SWEETNESS_ORDER.index(r[slot]) - SWEETNESS_ORDER.index(want[slot]))
                    else:
                        d += w
                elif not want[slot]:
                    # Unspecified: prefer the "standard" version (or no-milk when "kosong" was asked).
                    if slot == "sweetness_level" and r[slot] != "Normal":
                        d += 0.1
                    if slot == "milk_type":
                        if prefer_no_milk:
                            d += 0.01 * (0 if r[slot] == "None" else 1 + MILK_ORDER.index(r[slot]))
                        else:
                            d += 0.01 * MILK_ORDER.index(r[slot])
            return d

        hint = set(hint_text.lower().split())

        def name_overlap(r: dict) -> int:
            return -len(hint & set(re.sub(r"[(),]", " ", r["drink_name"].lower()).split()))
        best = min(fam.rows, key=lambda r: (distance(r), name_overlap(r), r["price_rm"]))
        changed = [s for s in weights if want[s] and best[s] != want[s]]
        return best, changed

    # --------------------------------------------------------------- browsing
    def menu(self, temperature: Optional[str] = None, group: Optional[str] = None) -> List[dict]:
        items = []
        for fam in self.families.values():
            if group and group != "all" and group not in fam.groups:
                continue
            if temperature and temperature not in fam.options["temperature"]:
                continue
            row = fam.default_row(temperature)
            items.append(self.to_card(row, from_price=fam.min_price(temperature)))
        items.sort(key=lambda c: (c["from_price"], c["family_name"]))
        return items

    def recommend(self, max_price: Optional[float] = None, max_inclusive: bool = False,
                  min_price: Optional[float] = None, min_inclusive: bool = False,
                  group: Optional[str] = None, temperature: Optional[str] = None,
                  lactose_free: bool = False, low_sugar: bool = False,
                  low_calorie: bool = False, low_caffeine: bool = False,
                  gluten_free: bool = False, reco_mode: Optional[str] = None) -> List[dict]:
        """Products that satisfy every constraint, one (best-fitting) variant per family.

        Prices are compared numerically using the KB price_rm column:
        'below RM10' keeps only price < 10.00; 'within RM10' keeps price <= 10.00.
        """
        def num_or(val, fallback: float) -> float:
            return fallback if pd.isna(val) else float(val)

        def ok(r: dict) -> bool:
            p = r["price_rm"]
            if max_price is not None and (p > max_price if max_inclusive else p >= max_price):
                return False
            if min_price is not None and (p < min_price if min_inclusive else p <= min_price):
                return False
            if temperature and r["temperature"] != temperature:
                return False
            if lactose_free and r["contains_lactose"]:
                return False
            if gluten_free and r["contains_gluten"]:
                return False
            if low_sugar and (pd.isna(r["sugars_g"]) or r["sugars_g"] > 8):
                return False
            if low_calorie and (pd.isna(r["calories"]) or r["calories"] > 70):
                return False
            if low_caffeine and (pd.isna(r["caffeine_mg"]) or r["caffeine_mg"] > 50):
                return False
            return True

        health_sorted = bool((low_sugar or low_calorie or reco_mode in ("low_sugar", "low_calorie"))
                             and reco_mode != "cheapest")
        cards = []
        for fam in self.families.values():
            if group and group != "all" and group not in fam.groups:
                continue
            candidates = [r for r in fam.rows if ok(r)]
            if not candidates:
                continue
            default = fam.default_row(temperature)
            if reco_mode == "cheapest":
                pick = sorted(
                    candidates,
                    key=lambda r: (
                        r["price_rm"],
                        num_or(r["sugars_g"], 999.0) if (low_sugar or low_calorie) else 0.0,
                        r["sweetness_level"] != "Normal",
                        MILK_ORDER.index(r["milk_type"]),
                    ),
                )[0]
            elif health_sorted:
                pick = sorted(
                    candidates,
                    key=lambda r: (
                        num_or(r["sugars_g"], 999.0),
                        num_or(r["calories"], 999.0),
                        0 if r["milk_type"] == "None" else (1 if r["milk_type"] == "Evaporated Milk" else 2),
                        r["price_rm"],
                    ),
                )[0]
            elif reco_mode == "most_expensive":
                pick = sorted(
                    candidates,
                    key=lambda r: (-r["price_rm"], r["sweetness_level"] != "Normal", MILK_ORDER.index(r["milk_type"])),
                )[0]
            elif reco_mode == "strong_caffeine":
                pick = sorted(
                    candidates,
                    key=lambda r: (-num_or(r["caffeine_mg"], 0.0), r["sweetness_level"] != "Normal", r["price_rm"]),
                )[0]
            elif reco_mode == "mild_sweet":
                pick = sorted(
                    candidates,
                    key=lambda r: (
                        0 if str(r.get("bitter_level", "")).lower() == "low" else 1,
                        MILK_ORDER.index(r["milk_type"]),
                        0 if r["sweetness_level"] == "Normal" else 1,
                        r["price_rm"],
                    ),
                )[0]
            elif reco_mode == "low_caffeine":
                pick = sorted(
                    candidates,
                    key=lambda r: (
                        0 if "coffee" not in fam.groups else 1,
                        num_or(r["caffeine_mg"], 999.0),
                        r["sweetness_level"] != "Normal",
                        MILK_ORDER.index(r["milk_type"]),
                        r["price_rm"],
                    ),
                )[0]
            elif default in candidates:
                pick = default
            else:
                pick = sorted(candidates, key=lambda r: (r["sweetness_level"] != "Normal",
                                                         MILK_ORDER.index(r["milk_type"]), r["price_rm"]))[0]
            cards.append(self.to_card(pick))

        if reco_mode == "cheapest":
            cards.sort(key=lambda c: (
                c["price_rm"],
                c["sugars_g"] if (low_sugar or low_calorie) and c["sugars_g"] is not None else 0.0,
                c["name"],
            ))
        elif health_sorted:
            cards.sort(key=lambda c: (
                c["sugars_g"] if c["sugars_g"] is not None else 999.0,
                c["calories"] if c["calories"] is not None else 999.0,
                c["price_rm"],
                c["name"],
            ))
        elif reco_mode == "most_expensive":
            cards.sort(key=lambda c: (-c["price_rm"], c["name"]))
        elif reco_mode == "strong_caffeine":
            cards.sort(key=lambda c: (-(c["caffeine_mg"] or 0.0), c["price_rm"], c["name"]))
        elif reco_mode == "low_caffeine":
            cards.sort(key=lambda c: (0 if "coffee" not in c["groups"] else 1, c["caffeine_mg"] if c["caffeine_mg"] is not None else 999.0, c["price_rm"]))
        elif reco_mode == "mild_sweet":
            order = ["milo", "teh", "neslo", "white coffee", "teh limau", "cham", "kopi", "americano"]
            cards.sort(key=lambda c: (order.index(c["family"]) if c["family"] in order else 99, c["price_rm"]))
        elif reco_mode == "signature":
            order = ["kopi", "teh", "cham", "white coffee", "teh limau", "milo", "neslo", "americano"]
            cards.sort(key=lambda c: (order.index(c["family"]) if c["family"] in order else 99, c["price_rm"]))
        elif reco_mode == "beginner":
            order = ["white coffee", "milo", "teh", "kopi", "cham", "teh limau", "neslo", "americano"]
            cards.sort(key=lambda c: (order.index(c["family"]) if c["family"] in order else 99, c["price_rm"]))
        elif reco_mode == "simple":
            order = ["kopi", "teh", "teh limau", "milo", "cham", "white coffee", "neslo", "americano"]
            cards.sort(key=lambda c: (order.index(c["family"]) if c["family"] in order else 99, c["price_rm"]))
        else:
            cards.sort(key=lambda c: (c["price_rm"], c["name"]))
        return cards

    # ------------------------------------------------------------ presentation
    def describe(self, row: dict) -> Dict[str, str]:
        base_ms, base_zh = _BASE_TEXT.get(row["family"], (row["family_name"] if "family_name" in row else row["drink_name"],) * 2)
        milk_ms, milk_zh = _MILK_TEXT[row["milk_type"]]
        sw_ms, sw_zh = _SWEET_TEXT.get(row["sweetness_level"], ("", ""))
        tp_ms, tp_zh = _TEMP_TEXT.get(row["temperature"], ("", ""))
        if row["family"] in ("americano", "teh limau"):
            ms = f"{base_ms}, {tp_ms}, {sw_ms}."
            zh = f"{base_zh}，{tp_zh}，{sw_zh}。"
        else:
            ms = f"{base_ms}, {tp_ms}, {milk_ms}, {sw_ms}."
            zh = f"{base_zh}，{tp_zh}，{milk_zh}，{sw_zh}。"
        en = str(row.get("description") or "").strip() or row["drink_name"]
        return {"en": en, "ms": ms[0].upper() + ms[1:], "zh": zh}

    def cup_colour(self, family: str) -> str:
        for kw, colour in _CUP_COLOURS:
            if kw in family:
                return colour
        return "#4A2C1D"

    def to_card(self, row: dict, from_price: Optional[float] = None) -> dict:
        fam = self.families[row["family"]]

        def num(v):
            return None if pd.isna(v) else float(v)
        return {
            "id": row["drink_id"],
            "name": row["drink_name"],
            "family": row["family"],
            "family_name": fam.name,
            "groups": sorted(fam.groups),
            "price_rm": round(float(row["price_rm"]), 2),
            "from_price": round(float(from_price if from_price is not None else row["price_rm"]), 2),
            "temperature": row["temperature"],
            "sweetness_level": row["sweetness_level"],
            "milk_type": row["milk_type"],
            "calories": num(row["calories"]),
            "sugars_g": num(row["sugars_g"]),
            "caffeine_mg": num(row["caffeine_mg"]),
            "contains_lactose": bool(row["contains_lactose"]),
            "contains_gluten": bool(row["contains_gluten"]),
            "allergens": row.get("allergens_summary") or None,
            "description": self.describe(row),
            "colour": self.cup_colour(row["family"]),
            "options": fam.options,
        }


KB = KnowledgeBase()
