"""Human-in-the-loop corrections ("allow humans to correct it and learn over time").

Flow
----
1. Customer taps "Correct me" under a reply, chooses what they actually meant
   and ticks the consent box.             -> POST /api/corrections
2. The record is appended to data/corrections/pending_corrections.jsonl.
   Nothing is learned automatically from a single unverified response.
3. A team member runs  python scripts/review_corrections.py  to approve or
   reject each record. Approved sentences go to
   NLP_Datasets/approved_corrections.csv (used by the training notebook as an
   extra human-authored source) and approved aliases go to
   NLP_Datasets/approved_aliases.json (loaded by the backend at start-up).
4. The models are retrained in the notebook and the new .joblib files replace
   the old ones.

Privacy safeguards: records are stored only with explicit consent, carry no
session id or IP address, and e-mail addresses / phone numbers are masked.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Dict, Optional

from . import config

_lock = threading.Lock()
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"(?:\+?6?0)?1\d[-\s]?\d{3,4}[-\s]?\d{3,4}|\b\d{9,}\b")

ALLOWED_INTENTS = {
    "order_drink", "modify_order", "price_query", "recommend", "health_query", "navigate_menu",
    "review_order", "navigate_payment", "payment_query", "order_confirm", "cancel_order",
    "navigate_home", "greet", "thanks", "out_of_scope", "other",
}
ALLOWED_SLOT_KEYS = {"family", "temperature", "sweetness_level", "milk_type", "ice_level", "quantity", "max_price"}


def mask_pii(text: str) -> str:
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))


def _append(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _lock, open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_correction(utterance: str, predicted_intent: Optional[str], corrected_intent: Optional[str],
                    predicted_slots: Optional[Dict], corrected_slots: Optional[Dict], algorithm: Optional[str],
                    ui_lang: str, consent: bool, comment: str = "") -> dict:
    if not consent:
        raise ValueError("consent_required")
    if corrected_intent and corrected_intent not in ALLOWED_INTENTS:
        raise ValueError("unknown_intent")
    utterance = mask_pii(utterance.strip())[: config.MAX_UTTERANCE_CHARS]
    if not utterance:
        raise ValueError("empty_utterance")
    record = {
        "id": uuid.uuid4().hex[:12],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "pending",
        "utterance": utterance,
        "predicted_intent": predicted_intent,
        "corrected_intent": corrected_intent,
        "predicted_slots": {k: v for k, v in (predicted_slots or {}).items() if k in ALLOWED_SLOT_KEYS},
        "corrected_slots": {k: v for k, v in (corrected_slots or {}).items() if k in ALLOWED_SLOT_KEYS},
        "algorithm": algorithm,
        "ui_lang": ui_lang,
        "comment": mask_pii(comment.strip())[:200],
        "consent": True,
        "source": "kiosk_customer_correction",
    }
    _append(config.PENDING_CORRECTIONS_PATH, record)
    return record


def suggest_alias(slang: str, meaning: str, consent: bool = True) -> dict:
    record = {
        "id": uuid.uuid4().hex[:12],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "pending",
        "slang": slang,
        "meaning": meaning,
        "consent": bool(consent),
        "source": "kiosk_teach_command",
    }
    _append(config.PENDING_ALIASES_PATH, record)
    return record


_RESERVED = {"kopi", "teh", "cham", "milo", "neslo", "americano", "kosong", "peng", "panas", "ais",
             "suam", "tarik", "limau", "c", "o", "pay", "bayar", "cancel", "batal", "confirm"}


def validate_alias(slang: str, meaning: str) -> tuple:
    k = re.sub(r"\s+", " ", slang.strip().lower())
    v = re.sub(r"\s+", " ", meaning.strip().lower())
    if not k or not v:
        raise ValueError("empty")
    if len(k) > 40 or len(v) > 60:
        raise ValueError("too_long")
    if k in _RESERVED:
        raise ValueError("reserved")
    if not re.fullmatch(r"[\w\s一-鿿'-]+", k) or not re.fullmatch(r"[\w\s一-鿿'-]+", v):
        raise ValueError("invalid_chars")
    return k, v
