"""Central configuration: file paths and constants used across the backend."""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "NLP_Datasets")
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")
INDEX_HTML = os.path.join(BASE_DIR, "index.html")

KB_PATH = os.path.join(DATA_DIR, "unified_coffee_kb.csv")
SHORTFORM_PATH = os.path.join(DATA_DIR, "shortform-dict.json")

# Aliases that a human reviewer has APPROVED (see scripts/review_corrections.py).
APPROVED_ALIAS_PATH = os.path.join(DATA_DIR, "approved_aliases.json")
# Legacy file written by the old "teach:" command (entries were never reviewed).
# It is NOT loaded automatically any more; the review script can import it.
LEGACY_LEARNED_SLANG_PATH = os.path.join(DATA_DIR, "learned_slang.json")

# Human corrections waiting for review (JSON Lines, one record per line).
CORRECTIONS_DIR = os.path.join(BASE_DIR, "data", "corrections")
PENDING_CORRECTIONS_PATH = os.path.join(CORRECTIONS_DIR, "pending_corrections.jsonl")
PENDING_ALIASES_PATH = os.path.join(CORRECTIONS_DIR, "pending_aliases.jsonl")

# Three intent classifiers exported by the training notebook.
MODEL_FILES = {
    "naive_bayes": os.path.join(MODELS_DIR, "intent_naive_bayes.joblib"),
    "logistic_regression": os.path.join(MODELS_DIR, "intent_logistic_regression.joblib"),
    "linear_svm": os.path.join(MODELS_DIR, "intent_linear_svm.joblib"),
}
MODEL_REPORT_PATH = os.path.join(MODELS_DIR, "model_report.json")

SUPPORTED_UI_LANGS = ("en", "ms", "zh")

# Vending rules
MAX_CUPS_PER_ORDER = 3
PREPARATION_SECONDS = 20  # simulated preparation duration shown by the animation

# Below this probability the ML intent is treated as "uncertain" and the
# documented rule-based cues / dialogue context decide instead.
ML_CONFIDENCE_THRESHOLD = 0.40

MAX_UTTERANCE_CHARS = 500
