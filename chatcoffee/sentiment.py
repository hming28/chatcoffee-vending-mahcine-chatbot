"""Text-based tone and sentiment.

IMPORTANT: this analyses the WORDS the customer used (typed or transcribed).
It does not analyse the sound of the voice. Real vocal-tone/emotion recognition
would need acoustic features (pitch, energy, speaking rate) and a labelled
emotional-speech dataset to train and evaluate; neither is available in this
project, so no vocal-emotion claim is made. See docs/NLP_METHODS.md.

Lexicon sources: the slang_positive / slang_negative / intensifiers / negators
sections of NLP_Datasets/shortform-dict.json plus small hand-written lists below.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict

from . import config

_EXTRA_POS = {"good", "great", "love", "thanks", "thank", "terima", "kasih", "sedap", "nice", "best",
              "mantap", "awesome", "perfect", "ok", "okay", "好", "棒", "谢谢", "好喝", "不错"}
_EXTRA_NEG = {"bad", "wrong", "salah", "silap", "slow", "lambat", "angry", "annoying", "useless", "stupid",
              "hate", "worst", "tak faham", "不对", "错", "慢", "差", "生气", "听不懂"}
_NEGATORS = {"not", "no", "tak", "tidak", "bukan", "x", "never", "不", "没"}


def _load_lexicon():
    pos, neg, inten = set(_EXTRA_POS), set(_EXTRA_NEG), {}
    if os.path.exists(config.SHORTFORM_PATH):
        try:
            with open(config.SHORTFORM_PATH, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            pos |= {k.lower() for k in raw.get("slang_positive", {})}
            neg |= {k.lower() for k in raw.get("slang_negative", {})}
            inten = {k.lower(): float(v) for k, v in raw.get("intensifiers", {}).items()
                     if isinstance(v, (int, float))}
        except (OSError, ValueError):
            pass
    # "sweet" and "confirm" are domain words here, not sentiment words.
    pos -= {"sweet", "confirm", "on", "power"}
    return pos, neg, inten


POSITIVE, NEGATIVE, INTENSIFIERS = _load_lexicon()


def analyse_text_sentiment(text: str) -> Dict[str, object]:
    t = text.lower()
    tokens = re.findall(r"[a-z]+|[一-鿿]+", t)
    score = 0.0
    for i, tok in enumerate(tokens):
        polarity = 1 if tok in POSITIVE else (-1 if tok in NEGATIVE else 0)
        if not polarity:
            for phrase in NEGATIVE:
                if len(phrase) > 1 and not phrase.isascii() and phrase in tok:
                    polarity = -1
                    break
        if not polarity:
            continue
        weight = INTENSIFIERS.get(tokens[i - 1], 1.0) if i > 0 else 1.0
        if i > 0 and tokens[i - 1] in _NEGATORS:
            polarity = -polarity
        score += polarity * weight
    label = "positive" if score >= 1 else ("negative" if score <= -1 else "neutral")
    return {"label": label, "score": round(score, 2)}


def detect_tone(text: str) -> str:
    """Conversational tone from wording: Urgent, Frustrated, Exploratory or Neutral."""
    t = text.lower()
    if (re.search(r"\b(?:cepat|urgent|rush|hurry|fast|quick|quickly|asap|catch\s+(?:lrt|mrt|bus|train|flight)|"
                  r"late\s+already|lambat\s+dah)\b", t)
            or any(w in text for w in ["赶时间", "快点", "快一点", "很赶", "来不及"])):
        return "Urgent"
    if (re.search(r"\b(?:wrong|salah|silap|tak\s+faham|tidak\s+faham|stupid|useless|annoying|frust|"
                  r"kenapa\s+salah|not\s+what\s+i)\b", t)
            or any(w in text for w in ["不对", "错了", "听不懂", "搞错"])):
        return "Frustrated"
    if (re.search(r"\b(?:recommend|suggest|cadang|rekomen|tak\s+tau|first\s+time|apa\s+sedap|which\s+one|"
                  r"what\s+should)\b", t)
            or any(w in text for w in ["推荐", "什么好喝", "第一次", "不知道喝什么"])):
        return "Exploratory"
    return "Neutral"
