"""Text preprocessing for Malay-English (Rojak) and Chinese customer messages.

Pipeline used for BOTH training (notebook) and live inference (backend):

    raw text
      -> basic_clean()            lower-case, separate CJK/Latin, strip punctuation (keep decimals)
      -> split_kopitiam_compounds()  "champeng" -> "cham peng", "tehc" -> "teh c"
      -> normalise_aliases()      shortforms / slang -> standard words, using CONTEXT for
                                  ambiguous tokens (e.g. "x" = "tidak" only in a Malay sentence)
      -> normalise_for_model()    + space-separated CJK characters for the TF-IDF word analyser

Only the "shortforms" section of shortform-dict.json is used for replacement.
The "slang_positive" / "slang_negative" sections are sentiment lexicons
(see sentiment.py) - they are NOT used to rewrite text, because doing so
turned ordinary English words such as "cool", "sweet" or "nice" into Malay.
"""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Dict, Iterable, List, Optional, Tuple

from . import config

CJK = r"一-鿿"

# ---------------------------------------------------------------------------
# Lexicons used for context decisions and language identification
# ---------------------------------------------------------------------------
# Words shared by every language in this domain - they say nothing about
# which language the customer is speaking.
DOMAIN_SHARED = frozenset({
    "kopi", "teh", "cham", "milo", "neslo", "americano", "latte", "peng", "ping",
    "kosong", "siu", "siew", "dai", "gah", "ga", "kah", "c", "o", "boss", "rm",
    "tarik", "limau", "halia", "white", "coffee", "ok", "okay", "order",
})

MALAY_WORDS = frozenset({
    "nak", "mau", "mahu", "tak", "tidak", "boleh", "saya", "aku", "bagi", "satu", "dua",
    "tiga", "empat", "lima", "kurang", "manis", "gula", "susu", "panas", "sejuk", "ais",
    "berapa", "harga", "ada", "ini", "itu", "ni", "tu", "lah", "je", "jer", "dengan",
    "tanpa", "minta", "tolong", "sikit", "sedikit", "mana", "apa", "ke", "pun", "dah",
    "sudah", "belum", "lagi", "tukar", "ganti", "ubah", "bayar", "batal", "air", "minum",
    "minuman", "cawan", "gelas", "bawah", "atas", "murah", "mahal", "kat", "dekat",
    "untuk", "macam", "suam", "pekat", "cair", "sahaja", "kan", "kah", "yang", "dan",
    "atau", "jadi", "jangan", "cadang", "cadangkan", "sedap", "terima", "kasih", "mesin",
    "semak", "tunjuk", "pesanan", "bungkus", "tapau", "kafein", "kalori", "lemak",
    "xnak", "taknak", "takde", "tiada", "nk", "brp", "krg", "mns", "dulu", "sekarang",
    "skrg", "nanti", "boss", "bos", "abang", "kakak", "adik", "betul", "salah", "silap",
})

ENGLISH_WORDS = frozenset({
    "the", "a", "an", "i", "you", "we", "me", "my", "your", "it", "this", "that", "is",
    "are", "am", "was", "be", "want", "would", "like", "please", "can", "could", "may",
    "with", "without", "no", "not", "less", "more", "and", "or", "to", "of", "for", "in",
    "on", "at", "have", "has", "do", "does", "did", "how", "what", "which", "give", "get",
    "make", "one", "two", "three", "cup", "cups", "drink", "drinks", "sugar", "milk",
    "ice", "iced", "hot", "warm", "cold", "sweet", "price", "much", "cheap", "cheaper",
    "below", "under", "above", "show", "menu", "pay", "payment", "cancel", "change",
    "instead", "any", "some", "recommend", "suggest", "thanks", "thank", "yes", "hello",
    "hi", "just", "only", "also", "too", "very", "but", "so", "if", "then", "now",
    "there", "here", "where", "when", "why", "who", "need", "let", "okay", "sure",
    "hang", "ad", "sem", "lib", "uni", "org", "req", "sal", "times", "by", "card",
})

_ENGLISH_SHORTFORMS = frozenset({"pls", "plz", "thx", "tq", "cncl", "cnfrm", "oder"})

# Shortform keys that are ALSO ordinary English (or other-language) tokens.
# They are only normalised when the sentence is clearly Malay.
_EXPLICIT_AMBIGUOUS = frozenset({
    "x", "ad", "hang", "jap", "hp", "org", "uni", "lib", "sem", "req", "sal",
    "kak", "mak", "sok", "dia", "da", "tu", "mu", "ko", "tk", "sb", "pg", "gi",
    "lg", "bg", "kn", "pn", "mn", "ja", "tw", "sd", "gd", "wc", "kp",
})
# Coffee shop codes - only meaningful when the sentence is about drinks
# (e.g. "teh sd" = teh siu dai, but "SD card" is not).
_DOMAIN_CODES = frozenset({"sd", "gd", "wc", "kp", "kpi", "amer", "ksg"})

_DRINK_HINT = re.compile(
    r"\b(?:kopi|coffee|teh|tea|cham|milo|neslo|americano|limau|drink|minum|air|cup|cawan|"
    r"ais|ice|iced|peng|panas|hot|gula|sugar|manis|susu|milk|kosong|order)\b|[咖啡茶美禄]"
)

_lock = threading.Lock()


def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _load_shortforms() -> Dict[str, str]:
    raw = _load_json(config.SHORTFORM_PATH)
    table: Dict[str, str] = {}
    section = raw.get("shortforms", raw)
    for key, value in section.items():
        if isinstance(value, str) and key not in ("metadata",):
            table[key.strip().lower()] = value.strip().lower()
    # Protect words that must keep their literal meaning in this domain.
    for protected in ("kau", "on", "confirm", "balik", "dia", "adik", "bilik"):
        table.pop(protected, None)
    return table


SHORTFORMS: Dict[str, str] = _load_shortforms()
APPROVED_ALIASES: Dict[str, str] = {
    k.lower(): v.lower() for k, v in _load_json(config.APPROVED_ALIAS_PATH).items() if isinstance(v, str)
}
AMBIGUOUS_KEYS = frozenset(k for k in SHORTFORMS if k in ENGLISH_WORDS or k in _EXPLICIT_AMBIGUOUS)


def reload_approved_aliases() -> int:
    """Re-read approved_aliases.json (called after a reviewer approves new aliases)."""
    global APPROVED_ALIASES
    with _lock:
        APPROVED_ALIASES = {
            k.lower(): v.lower() for k, v in _load_json(config.APPROVED_ALIAS_PATH).items() if isinstance(v, str)
        }
    return len(APPROVED_ALIASES)


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------
def basic_clean(text: str) -> str:
    """Lower-case, split CJK from Latin/digits, remove punctuation but keep decimals (RM9.50)."""
    if not isinstance(text, str):
        return ""
    t = text.lower().replace("’", "'")
    t = re.sub(rf"([{CJK}])([a-z0-9])", r"\1 \2", t)
    t = re.sub(rf"([a-z0-9])([{CJK}])", r"\1 \2", t)
    t = re.sub(r"\brm\s*(?=\d)", "rm ", t)
    t = re.sub(rf"[^\w\s{CJK}.]", " ", t)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)  # drop dots that are not decimal points
    return re.sub(r"\s+", " ", t).strip()


def split_kopitiam_compounds(text: str) -> str:
    """Split fused kopitiam tokens, e.g. champeng -> cham peng, tehc -> teh c, kopio -> kopi o."""
    if not text:
        return text
    t = re.sub(r"\b(teh)(o)?(limau)(peng|ais|ice|panas)?\b", lambda m: " ".join(p for p in m.groups() if p), text)
    t = re.sub(r"\b(kopi|teh|cham|milo|neslo)(o|c)(peng|ping|ais|ice|iced|panas|suam|hot|kosong)?\b",
               lambda m: " ".join(p for p in m.groups() if p), t)
    t = re.sub(r"\b(kopi|teh|cham|milo|neslo)(peng|ping|ais|ice|iced|panas|suam|hot|tarik|kosong)\b", r"\1 \2", t)
    t = re.sub(r"\b(siu|siew|gah)(dai)\b", r"\1 \2", t)
    return re.sub(r"\s+", " ", t).strip()


def _language_evidence(tokens: Iterable[str]) -> Tuple[int, int]:
    ms = en = 0
    for tok in tokens:
        if tok in DOMAIN_SHARED or tok in _ENGLISH_SHORTFORMS:
            continue
        if tok in MALAY_WORDS or (tok in SHORTFORMS and tok not in AMBIGUOUS_KEYS):
            ms += 1
        elif tok in ENGLISH_WORDS:
            en += 1
    return ms, en


def normalise_aliases(text: str, session_aliases: Optional[Dict[str, str]] = None) -> Tuple[str, List[Dict[str, str]]]:
    """Replace shortforms/slang with standard words.

    Returns the normalised text and the list of rules that fired (for debugging
    and for the correction workflow). Precedence: session aliases taught by this
    customer > reviewer-approved aliases > shortform dictionary.
    """
    session_aliases = {k.lower(): v.lower() for k, v in (session_aliases or {}).items()}
    applied: List[Dict[str, str]] = []

    # 1. Multi-word aliases (longest first), from session + approved sets.
    multi = {k: v for k, v in {**APPROVED_ALIASES, **session_aliases}.items() if " " in k}
    for phrase in sorted(multi, key=len, reverse=True):
        pattern = re.compile(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])")
        if pattern.search(text):
            text = pattern.sub(multi[phrase], text)
            applied.append({"from": phrase, "to": multi[phrase], "source": "alias"})

    tokens = text.split()
    ms_ev, en_ev = _language_evidence(tokens)
    malay_context = ms_ev > en_ev or (ms_ev > 0 and en_ev == 0)
    drink_context = bool(_DRINK_HINT.search(text)) or len(tokens) <= 3

    out: List[str] = []
    for tok in tokens:
        if tok in session_aliases:
            new, source = session_aliases[tok], "session_alias"
        elif tok in APPROVED_ALIASES:
            new, source = APPROVED_ALIASES[tok], "approved_alias"
        elif tok in SHORTFORMS:
            if tok in _DOMAIN_CODES:
                ok = drink_context
            elif tok in AMBIGUOUS_KEYS:
                ok = malay_context
            else:
                ok = True
            if not ok:
                out.append(tok)
                continue
            new, source = SHORTFORMS[tok], "shortform"
        else:
            out.append(tok)
            continue
        if new != tok:
            applied.append({"from": tok, "to": new, "source": source})
        out.append(new)
    return " ".join(out), applied


def normalise(text: str, session_aliases: Optional[Dict[str, str]] = None) -> Tuple[str, List[Dict[str, str]]]:
    cleaned = split_kopitiam_compounds(basic_clean(text))
    return normalise_aliases(cleaned, session_aliases)


def normalise_for_model(text: str, session_aliases: Optional[Dict[str, str]] = None) -> str:
    """Exact text representation fed to the TF-IDF pipelines (training and inference)."""
    norm, _ = normalise(text, session_aliases)
    norm = re.sub(rf"([{CJK}])", r" \1 ", norm)
    return re.sub(r"\s+", " ", norm).strip()


# ---------------------------------------------------------------------------
# Language identification of the CUSTOMER MESSAGE (not the interface language)
# ---------------------------------------------------------------------------
def detect_language(text: str) -> Dict[str, object]:
    """Token-level language identification: returns primary language and code-switching flag."""
    if not text or not text.strip():
        return {"primary": "unknown", "mixed": False, "counts": {}}
    zh = len(re.findall(rf"[{CJK}]", text))
    tokens = re.findall(r"[a-z]+", text.lower())
    ms, en = _language_evidence(tokens)
    counts = {"zh": zh, "ms": ms, "en": en}
    present = [lang for lang, c in counts.items() if c > 0]
    if not present:
        primary = "unknown"
    else:
        # Chinese characters carry more information per symbol, scale them down.
        weighted = {"zh": zh / 2.0, "ms": ms, "en": en}
        top = max(weighted.values())
        winners = [lang for lang, score in weighted.items() if score == top]
        primary = winners[0] if len(winners) == 1 else "mixed"
    return {"primary": primary, "mixed": len(present) > 1, "counts": counts}
