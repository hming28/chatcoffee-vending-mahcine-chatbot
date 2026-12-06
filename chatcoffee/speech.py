"""Speech helpers: speech-to-text (Groq Whisper) and text-to-speech (Edge-TTS).

Speech-to-text engines actually implemented in this project
-----------------------------------------------------------
* "browser"            - Web Speech API in the customer's browser (Chrome / Edge).
                         Runs client-side; no server key needed. One recognition locale at a time
                         (chosen in Settings, independent of the interface language).
* "whisper_multitrack" - Whisper large-v3 on Groq, run 4x in parallel (auto, ms, en, zh);
                         each transcript is re-scored with the domain NLU and the best is kept.
                         Best for Malay-English code-switching. Needs GROQ_API_KEY on the server.
* "whisper_auto"       - Whisper large-v3-turbo on Groq, single automatic-language pass (faster).

Raw transcript vs. NLP text
---------------------------
The transcript Whisper actually produced is returned unchanged as ``raw_text`` (and ``text``) and is
what the customer sees in the chat. Kopitiam phonetic fixes ("copy oh" -> "kopi o") are returned
separately as ``nlp_text`` and are only used internally by the NLP pipeline.

The interface language is NOT used to choose the transcript: the customer may speak English while
the screen is in Malay, or mix languages in one sentence.

The Groq key is read from the environment / .env on the server and is never sent
to the browser. If no key is configured only the browser engine is offered.
"""

from __future__ import annotations

import asyncio
import os
import re
from typing import Dict, List, Optional, Tuple

import requests

from . import config
from .intent_models import REGISTRY
from .preprocess import normalise
from .slots import extract_slots

try:
    import edge_tts
except ImportError:  # pragma: no cover
    edge_tts = None

_HTTP = requests.Session()
GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def _load_env_key() -> str:
    path = os.path.join(config.BASE_DIR, ".env")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip().startswith("GROQ_API_KEY="):
                        return line.strip().split("=", 1)[1].strip().strip('"').strip("'")
        except OSError:
            pass
    return ""


_ENV_KEY = _load_env_key()


def groq_key() -> str:
    return os.environ.get("GROQ_API_KEY", "") or _ENV_KEY


def stt_engines() -> List[Dict[str, object]]:
    """Engines the UI may offer. 'browser' availability is decided client-side."""
    has_key = bool(groq_key())
    return [
        {"id": "browser", "server": False, "available": True},
        {"id": "whisper_multitrack", "server": True, "available": has_key,
         "reason": None if has_key else "GROQ_API_KEY not configured on the server"},
        {"id": "whisper_auto", "server": True, "available": has_key,
         "reason": None if has_key else "GROQ_API_KEY not configured on the server"},
    ]


DEFAULT_MULTILINGUAL_PROMPT = (
    "Coffee shop drinks order: coffee, tea, iced, hot, warm, less sugar, no sugar, "
    "milk, no milk, price, pay, card, cash, QR, receipt, menu, takeaway. "
    "Kopi, Teh, Teh C Peng, Cham, Milo, Neslo, Limau, Teh O Limau, Americano, White Coffee, "
    "Siu Dai, Gah Dai, Kosong, Panas, Suam, Ais, Peng, Kurang Manis, Tapau, Bungkus. "
    "南洋咖啡店点单：咖啡，奶茶，茶C，鸳鸯，美禄，美式，白咖啡，少甜，少糖，微糖，无糖，加糖，热，冰，走冰，少冰，打包。"
)
MS_PROMPT = "Pesanan Kopitiam: Kopi, Teh C Peng, Cham, Siu Dai, Kosong, Panas, Suam, Kurang Manis, Milo, Neslo, Ais, Limau, Teh O Limau, Bungkus, Tapau"
ZH_PROMPT = "南洋咖啡店点单：咖啡，奶茶，茶C，鸳鸯，美禄，少甜，无糖，微糖，冰，热，走冰，少冰，打包，白咖啡，美式"
EN_PROMPT = (
    "Coffee shop drinks order: coffee, tea, iced, hot, warm, less sugar, no sugar, "
    "milk, no milk, price, pay, card, cash, QR, receipt, menu, takeaway, "
    "Kopi, Teh, Milo, Cham, Neslo, Americano, White Coffee, Teh O Limau."
)

STT_PHONETIC_FIXES_PY = [
    # Multi-word sweetness / modifiers first
    (re.compile(r"\b(?:see\s*you\s*die|shoot\s*i|she\s*died|siu\s*die|sue\s*die|see\s*die|siew\s*dai|silver\s*die|siu\s*day|sho\s*dai|soda\s*die|seal\s*die)\b", re.IGNORECASE), "siu dai"),
    (re.compile(r"\b(?:god\s*die|gah\s*die|ga\s*die|got\s*die|gar\s*die|guard\s*die)\b", re.IGNORECASE), "gah dai"),
    (re.compile(r"\bpengkura(?:\s*manis)?\b", re.IGNORECASE), "peng kurang manis"),
    (re.compile(r"\b(?:crang\s*manis|orang\s*manis|kura\s*manis|kura2\s*manis|kura-kura\s*manis|kuran\s*manis|cool\s*rang\s*manis)\b", re.IGNORECASE), "kurang manis"),
    (re.compile(r"\bkorang\s*manus\b", re.IGNORECASE), "kurang manis"),
    (re.compile(r"\b(?:go\s*song|ko\s*song|car\s*song|cause\s*song|call\s*song|co\s*song|grow\s*song)\b", re.IGNORECASE), "kosong"),
    (re.compile(r"\b(?:to\s*pow|that\s*pow|top\s*up|ta\s*bao|tarbao|ta\s*pao|da\s*bao|tarpow|tabao|tar\s*bao)\b", re.IGNORECASE), "tapau"),
    (re.compile(r"\b(?:bangkus|boom\s*goose|bonkers|bung\s*kus|bankers)\b", re.IGNORECASE), "bungkus"),
    (re.compile(r"\b(?:milo\s*swam|mellow\s*swam|milo\s*warm)\b", re.IGNORECASE), "milo suam"),
    (re.compile(r"\b(?:swam|swan|soom|suan)\b", re.IGNORECASE), "suam"),
    (re.compile(r"\b(?:pan\s*us|pun\s*us|punas|penis|pa\s*nas)\b", re.IGNORECASE), "panas"),
    # Kopi / Teh combos with numbers / modifiers (guarded so ordinary English words like
    # "they see", "the old", "they all", "the sea", "coffee all", "copy" do not trigger fake slots)
    (re.compile(r"\b(?:copy|coffee|coppie|corpy|kopi)\s+o\s+0\b", re.IGNORECASE), "kopi o kosong"),
    (re.compile(r"\b(?:the|tea|they|tay|teh)\s+o\s+0\b", re.IGNORECASE), "teh o kosong"),
    (re.compile(r"\b(?:copy|coffee|coppie|corpy|kopi)\s+0\b", re.IGNORECASE), "kopi o kosong"),
    (re.compile(r"\b(?:the|tea|they|tay|teh)\s+0\b", re.IGNORECASE), "teh o kosong"),
    (re.compile(r"\b(?:coppie|corpy|kopi)\s*(?:all|old|oh|awl|ow|o)\b", re.IGNORECASE), "kopi o"),
    (re.compile(r"\bcopy\s+(?:oh|awl|ow|o)\b", re.IGNORECASE), "kopi o"),
    (re.compile(r"\bcoffee\s+(?:oh|o)\b", re.IGNORECASE), "kopi o"),
    (re.compile(r"\b(?:tay|teh)\s*(?:all|old|oh|awl|ow|o)\b", re.IGNORECASE), "teh o"),
    (re.compile(r"\btea\s+(?:oh|o)\b", re.IGNORECASE), "teh o"),
    (re.compile(r"\bthe\s+(?:oh|o)\b", re.IGNORECASE), "teh o"),
    (re.compile(r"\b(?:milo|mellow|my\s*low)\s+(?:all|old|oh|awl|ow|o)\b", re.IGNORECASE), "milo o"),
    (re.compile(r"\b(?:coppie|corpy|kopi)\s*(?:c|see|sea)\b", re.IGNORECASE), "kopi c"),
    (re.compile(r"\b(?:copy|coffee)\s+c\b", re.IGNORECASE), "kopi c"),
    (re.compile(r"\b(?:tay|teh)\s*(?:c|see|sea)\b", re.IGNORECASE), "teh c"),
    (re.compile(r"\b(?:tea|the)\s+c\b", re.IGNORECASE), "teh c"),
    (re.compile(r"\b(?:copy|coffee|coppie|corpy|kopi)\s+kosong\b", re.IGNORECASE), "kopi o kosong"),
    (re.compile(r"\b(?:the|tea|they|tay|teh)\s+kosong\b", re.IGNORECASE), "teh o kosong"),
    (re.compile(r"\b(?:milo|mellow|my\s*low)\s+kosong\b", re.IGNORECASE), "milo o kosong"),
    (re.compile(r"\b(?:copy\s*peng|coffee\s*peng|copy\s*pain|copy\s*pan|kopi\s*pong)\b", re.IGNORECASE), "kopi peng"),
    (re.compile(r"\b(?:kopi|teh|cham|milo|neslo|limau)\s+(?:pain|pen|pang|ping|pong|pan)\b", re.IGNORECASE), lambda m: re.sub(r"\b(?:pain|pen|pang|ping|pong|pan)\b", "peng", m.group(0), flags=re.IGNORECASE)),
    (re.compile(r"\b(?:white\s*copy|white\s*corpy)\b", re.IGNORECASE), "white coffee"),
    (re.compile(r"\b(?:the|tea|they|tay|teh)\s*tar[ie]k\b", re.IGNORECASE), "teh tarik"),
    (re.compile(r"\b(?:teh|tea|the)\s+(o\s+)?(ais\s+|ice\s+|peng\s+|panas\s+|hot\s+)?(?:limau|limo|limua|li\s*mau|lee\s*mau)\b", re.IGNORECASE),
     lambda m: "teh " + (m.group(1) or "o ").lower() + (m.group(2) or "").lower() + "limau"),
    (re.compile(r"\b(?:american\s+coffee|amerikano|amaricano|a\s*mericano)\b", re.IGNORECASE), "americano"),
    # Single word drinks / words
    (re.compile(r"^\s*bus\b", re.IGNORECASE), "Boss"),
    (re.compile(r"\bbus\b(?=\s*[,.]?\s*(?:bagi|tolong|order|nak|saya|i|can|one|satu|mau))", re.IGNORECASE), "Boss"),
    (re.compile(r"\b(?:coppie|corpy)\b", re.IGNORECASE), "kopi"),
    (re.compile(r"\bcopy(?=\s+(?:ais|ice|iced|peng|ping|panas|hot|suam|warm|kosong|siu|siew|gah|ga|kah|kurang|manis|tarik|susu|satu|dua|tiga|tapau|bungkus)\b)", re.IGNORECASE), "kopi"),
    (re.compile(r"\b(nak|mau|mahu|bagi|minta)\s+copy\b", re.IGNORECASE), r"\1 kopi"),
    (re.compile(r"\b(lemon|green|milk|bubble)\s+tea\b|\b(?:tea|tay)\b", re.IGNORECASE),
     lambda m: m.group(0) if m.group(1) else "teh"),
    (re.compile(r"\b(?:charm|chum|champ|chon|chan)\b(?!\s+(?:school|luck))", re.IGNORECASE), "cham"),
    (re.compile(r"\b(?:mellow|my\s*low|milow|mayo|me\s*low)\b", re.IGNORECASE), "milo"),
    (re.compile(r"\b(?:nestle|nesle|nest\s*lo|naslo|ness\s*lo|nesslo|nes\s*low|neslou)\b", re.IGNORECASE), "neslo"),
    (re.compile(r"\bping\b", re.IGNORECASE), "peng"),
    (re.compile(r"\b(?:limua|li\s*mau|lee\s*mau)\b", re.IGNORECASE), "limau"),
    # Chinese Kopitiam fixes
    (re.compile(r"咖啡[瓶病]", re.IGNORECASE), "咖啡冰"),
    (re.compile(r"美[露鹿路陆]", re.IGNORECASE), "美禄"),
    (re.compile(r"(?:原样|远洋|鸳阳)(?=\s*(?:冰|热|打包|一杯|两杯|少甜|少糖|微糖|无糖))", re.IGNORECASE), "鸳鸯"),
    (re.compile(r"少[填田天]", re.IGNORECASE), "少甜"),
    (re.compile(r"走兵", re.IGNORECASE), "走冰"),
    (re.compile(r"((?:咖啡|奶茶|美禄|白咖啡|茶|茶C|鸳鸯|美式|柠檬茶)\s*)大包", re.IGNORECASE), r"\1打包"),
]



def apply_phonetic_fixes(text: str) -> Tuple[str, bool]:
    """Kopitiam phonetic fixes for speech transcripts. Used for NLP only, never for display."""
    fixed = text
    for pattern, repl in STT_PHONETIC_FIXES_PY:
        fixed = pattern.sub(repl, fixed)
    return fixed, fixed != text


_DOMAIN_KEYWORDS = [
    "kopi", "coffee", "teh", "tea", "cham", "milo", "neslo", "limau", "lemon tea", "americano", "white coffee",
    "peng", "ais", "ice", "iced", "panas", "hot", "suam", "warm", "kosong", "siu dai", "siew dai",
    "gah dai", "kurang manis", "less sugar", "no sugar", "less ice", "no ice", "satu", "dua", "one", "two",
    "cup", "cups", "cawan", "sugar", "gula", "milk", "susu", "without", "tanpa", "with", "kurang", "less", "no",
    "manis", "sweet", "rm", "harga", "berapa", "price", "how", "much", "bawah", "below", "under",
    "nak", "want", "boleh", "can", "terima", "accept", "bayar", "pay", "macam", "mana", "saya", "i", "tak",
    "kad", "card", "tunai", "cash", "resit", "receipt", "duitnow", "tng", "qr",
    "batal", "cancel", "tukar", "change", "tambah", "add", "boss", "minuman", "drink", "drinks", "menu",
    "have", "get", "order", "please", "show", "takeaway", "tapau", "bungkus", "confirm", "proceed",
    "咖啡", "奶茶", "鸳鸯", "美禄", "白咖啡", "美式", "柠檬茶", "少甜", "少糖", "无糖", "冰", "热", "温", "一杯", "两杯",
    "多少钱", "菜单", "收据", "现金", "刷卡", "取消", "打包",
]

_LATIN_KEYWORD_PATTERNS = []
_CJK_KEYWORDS = []
for _kw in _DOMAIN_KEYWORDS:
    if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", _kw):
        _CJK_KEYWORDS.append(_kw)
    elif _kw == "rm":
        _LATIN_KEYWORD_PATTERNS.append(re.compile(r"\brm(?=\b|\d)", re.IGNORECASE))
    else:
        _LATIN_KEYWORD_PATTERNS.append(
            re.compile(r"\b" + r"\s+".join(re.escape(part) for part in _kw.split()) + r"\b", re.IGNORECASE)
        )

# Whisper frequently hallucinates Japanese/Korean text or subtitle boilerplate on silence/noise.
_HALLUCINATION_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff\uac00-\ud7af]")
_HALLUCINATION_PHRASES = (
    "thank you for watching", "thanks for watching", "subtitles by", "amara.org",
    "terima kasih kerana menonton", "请不吝点赞", "谢谢观看", "感谢收看", "字幕提供",
)


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def text_script(text: str) -> str:
    """'cjk', 'latin', 'mixed' or 'none' - used to spot a forced-language track that translated."""
    cjk = len(_CJK_RE.findall(text or ""))
    latin = len(_LATIN_WORD_RE.findall(text or ""))
    if cjk == 0 and latin == 0:
        return "none"
    if cjk == 0:
        return "latin"
    if latin == 0:
        return "cjk"
    return "mixed"


def _is_hallucination(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if _HALLUCINATION_SCRIPT_RE.search(t):
        return True
    low = t.lower()
    return any(p in low for p in _HALLUCINATION_PHRASES)


def score_candidate(text: str) -> Tuple[float, Dict[str, object]]:
    """Domain re-scoring of one Whisper transcript (more coffee slots/keywords = more plausible)."""
    if not text or not text.strip():
        return -100.0, {"fixed_text": "", "slots": {}, "changed": False}
    fixed, changed = apply_phonetic_fixes(text.strip())
    norm, _ = normalise(fixed)
    slots = extract_slots(fixed)
    for k, v in extract_slots(norm).items():
        slots.setdefault(k, v)
    pred = REGISTRY.predict(fixed)
    low = fixed.lower()
    vocab = sum(1 for pat in _LATIN_KEYWORD_PATTERNS if pat.search(low)) + sum(1 for kw in _CJK_KEYWORDS if kw in fixed)
    slot_score = (3.5 * ("base_drink" in slots) + 2.0 * ("sweetness_level" in slots)
                  + 2.0 * ("temperature" in slots) + 1.5 * ("milk_type" in slots) + 1.0 * ("ice_level" in slots))
    if len(slots) >= 2:
        slot_score += len(slots) * 1.5
    intent_score = 2.0 * pred["confidence"] if pred["intent"] not in (None, "out_of_scope") else 0.0
    penalty = 0.0
    words = low.split()
    if len(words) > 3 and len(set(words)) / len(words) < 0.4:
        penalty += 15.0
    if re.search(r"(.{2,10}?)\1{2,}", fixed):
        penalty += 15.0
    score = slot_score + min(vocab * 1.5, 9.0) + intent_score - penalty
    return score, {"fixed_text": fixed, "slots": slots, "changed": changed}


def _groq_call(audio: bytes, filename: str, mime: str, model: str, lang: Optional[str], prompt: str):
    data = {"model": model, "prompt": prompt, "temperature": "0.0"}
    if lang:
        data["language"] = lang
    key = groq_key()
    r = _HTTP.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"},
                   files={"file": (filename, audio, mime)}, data=data, timeout=25)
    if r.status_code == 429 and model != "whisper-large-v3-turbo":
        data["model"] = "whisper-large-v3-turbo"
        r = _HTTP.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"},
                       files={"file": (filename, audio, mime)}, data=data, timeout=25)
    return r


async def transcribe(audio: bytes, filename: str, mime: str, engine: str) -> Dict[str, object]:
    """Return {"status": "success"|"empty"|"error", "raw_text", "text", "nlp_text", "engine", ...}.

    ``raw_text`` / ``text`` are the transcript exactly as recognised (shown to the customer);
    ``nlp_text`` has the phonetic fixes applied and is for internal NLP processing only.
    """
    if not groq_key():
        return {"status": "error", "code": "no_key", "message": "GROQ_API_KEY is not configured on the server"}
    if len(audio) > 10 * 1024 * 1024:
        return {"status": "error", "code": "too_large", "message": "Audio exceeds 10 MB"}
    if len(audio) < 800:
        return {"status": "empty", "text": "", "message": "Recording too short"}

    if engine == "whisper_auto":
        try:
            r = await asyncio.to_thread(_groq_call, audio, filename, mime, "whisper-large-v3-turbo", None,
                                        DEFAULT_MULTILINGUAL_PROMPT)
        except requests.RequestException as exc:
            return {"status": "error", "code": "network", "message": str(exc)[:200]}
        if r.status_code != 200:
            return {"status": "error", "code": f"http_{r.status_code}", "message": r.text[:200]}
        raw = (r.json().get("text") or "").strip()
        if not raw or _is_hallucination(raw):
            return {"status": "empty", "text": "", "message": "No speech detected"}
        fixed, changed = apply_phonetic_fixes(raw)
        # Whisper auto gives no per-utterance confidence here, so no review flag is invented.
        return {"status": "success", "text": raw, "raw_text": raw, "nlp_text": fixed, "phonetic_fix": changed,
                "needs_review": False, "engine": "whisper-large-v3-turbo (auto)"}

    tracks = [("auto", None, DEFAULT_MULTILINGUAL_PROMPT), ("en", "en", EN_PROMPT),
              ("ms", "ms", MS_PROMPT), ("zh", "zh", ZH_PROMPT)]

    def run(track):
        name, lang, prompt = track
        try:
            r = _groq_call(audio, filename, mime, "whisper-large-v3", lang, prompt)
            if r.status_code == 200:
                return name, (r.json().get("text") or "").strip(), None
            return name, "", f"HTTP {r.status_code}"
        except requests.RequestException as exc:
            return name, "", str(exc)[:120]

    results = await asyncio.gather(*[asyncio.to_thread(run, t) for t in tracks])
    return select_best_track(results)


def select_best_track(results: List[Tuple[str, str, Optional[str]]]) -> Dict[str, object]:
    """Choose the transcript from the (track, text, error) results of the four Whisper tracks.

    * The interface language gives no bonus: only the audio-based transcripts and their domain score count.
    * A track forced to Chinese on Latin-script speech (or forced to Malay/English on Chinese speech)
      usually returns a TRANSLATION, not a transcription. The unforced "auto" track tells us which script was
      actually spoken, so such candidates get a score penalty (listed in "rejected" as likely translations).
    * Ties go to the unforced auto track.
    """
    candidates, rejected, errors, any_ok = [], [], [], False
    texts = {name: text for name, text, err in results if not err}
    auto_text = texts.get("auto") or ""
    auto_script = text_script(auto_text) if auto_text and not _is_hallucination(auto_text) else "none"
    auto_words = set(_words(auto_text)) if auto_script != "none" else set()
    for name, text, err in results:
        if err:
            errors.append(f"{name}: {err}")
            continue
        any_ok = True
        if not text or _is_hallucination(text):
            continue
        script = text_script(text)
        score, info = score_candidate(text)
        note = None
        if name != "auto" and ((auto_script == "latin" and script == "cjk") or (auto_script == "cjk" and script == "latin")):
            # Different script from the unforced track: most likely a translation. Penalised (not dropped),
            # so a clearly better transcript can still win for mixed Chinese / Malay / English speech.
            score -= 5.0
            note = "script differs from auto track (likely translated)"
            rejected.append({"track": name, "raw": text, "reason": note})
        elif name != "auto" and auto_script == "latin" and script == "latin" and len(auto_words) >= 1:
            # Same script: check word overlap with the unforced auto track to prevent forced
            # tracks from translating English into Malay (or Malay into English).
            words = set(_words(text))
            overlap = len(words & auto_words) / max(1, len(words | auto_words))
            fixed_auto_norm = re.sub(r"[\W_]+", " ", apply_phonetic_fixes(auto_text)[0].lower()).strip()
            fixed_text_norm = re.sub(r"[\W_]+", " ", apply_phonetic_fixes(text)[0].lower()).strip()
            phonetic_same = bool(fixed_auto_norm and fixed_auto_norm == fixed_text_norm)
            if len(auto_words) == 1:
                if overlap < 0.4 and not phonetic_same:
                    score -= 8.0
                    note = f"word differs from 1-word auto track ({overlap:.2f})"
            elif overlap < 0.4 and not phonetic_same:
                fixed_auto_words = set(_words(fixed_auto_norm))
                fixed_words = set(_words(fixed_text_norm))
                fixed_overlap = len(fixed_words & fixed_auto_words) / max(1, len(fixed_words | fixed_auto_words))
                if fixed_overlap < 0.4:
                    score -= 8.0
                    note = f"low word overlap with auto track ({overlap:.2f})"
            if note is None and name in ("en", "ms") and overlap >= 0.75:
                score += 2.0 * overlap
        candidates.append({"track": name, "text": text, "nlp_text": info["fixed_text"], "raw": text,
                           "score": round(score, 2), "changed": info["changed"], "note": note})
    if not candidates:
        if any_ok:
            return {"status": "empty", "text": "", "message": "No speech detected"}
        return {"status": "error", "code": "all_tracks_failed", "message": "; ".join(errors)[:300]}
    priority = {"auto": 3, "en": 1, "ms": 1, "zh": 0}
    candidates.sort(key=lambda c: (c["score"], priority[c["track"]]), reverse=True)
    best = candidates[0]
    # Review flag from real evidence only: another track in the SAME script (so not just a translation of a
    # mixed-language sentence) heard different words and scored almost the same.
    simple = lambda t: re.sub(r"[\W_]+", " ", t.lower()).strip()
    rivals = [c for c in candidates[1:] if not c["note"] and text_script(c["raw"]) == text_script(best["raw"])]
    needs_review = bool(rivals) and simple(rivals[0]["raw"]) != simple(best["raw"]) and best["score"] - rivals[0]["score"] < 1.0
    return {"status": "success", "text": best["raw"], "raw_text": best["raw"], "nlp_text": best["nlp_text"],
            "phonetic_fix": best["changed"], "best_track": best["track"], "needs_review": needs_review,
            "candidates": candidates, "rejected": rejected, "engine": "whisper-large-v3 (multi-track)"}


async def synthesize(text: str, lang: str) -> Tuple[Optional[bytes], str]:
    """Neural TTS via Microsoft Edge-TTS (needs internet). Returns (mp3 bytes, voice) or (None, error)."""
    if edge_tts is None:
        return None, "edge-tts not installed"
    voice = {"zh": "zh-CN-XiaoxiaoNeural", "ms": "ms-MY-YasminNeural"}.get(lang, "en-SG-LunaNeural")
    clean = re.sub(r"（[^）]*）|\([^)]*\)", "", text).replace("*", "").strip() or text
    try:
        audio = bytearray()
        async for chunk in edge_tts.Communicate(clean[:500], voice, rate="+15%").stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
        return (bytes(audio), voice) if audio else (None, "empty audio")
    except Exception as exc:  # noqa: BLE001 - network / service errors
        return None, str(exc)[:200]
