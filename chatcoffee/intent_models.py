"""Intent classification with three interchangeable trained models.

The training notebook exports one scikit-learn Pipeline per algorithm:

    models/intent_naive_bayes.joblib           Multinomial Naive Bayes
    models/intent_logistic_regression.joblib   Logistic Regression
    models/intent_linear_svm.joblib            Linear Support Vector Machine

Each file is a dict: {"pipeline", "algorithm", "display_name", "classes",
"metrics", "data_sources", "provenance_status", "sklearn_version", ...}.

The backend loads every available file at start-up. The customer (Settings
panel) chooses which one is used; the choice is sent with every /api/chat
request, so switching is immediate and genuinely changes inference.
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Dict, List, Optional

import numpy as np

from . import config
from .preprocess import normalise_for_model

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None

DISPLAY_NAMES = {
    "naive_bayes": "Multinomial Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
}


class IntentModelRegistry:
    def __init__(self) -> None:
        self.models: Dict[str, dict] = {}
        self.errors: Dict[str, str] = {}
        self.default_algorithm: Optional[str] = None
        self.report: dict = {}
        self.load()

    def load(self) -> None:
        self.models.clear()
        self.errors.clear()
        if joblib is None:
            self.errors["all"] = "joblib is not installed"
            return
        for algo, path in config.MODEL_FILES.items():
            if not os.path.exists(path):
                self.errors[algo] = "model file not found - run the training notebook"
                continue
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    artifact = joblib.load(path)
                artifact.setdefault("algorithm", algo)
                artifact.setdefault("display_name", DISPLAY_NAMES[algo])
                artifact["classes"] = [str(c) for c in artifact["pipeline"].classes_]
                artifact["load_warnings"] = [str(w.message)[:200] for w in caught]
                self.models[algo] = artifact
            except Exception as exc:  # noqa: BLE001 - report any loading failure to the UI
                self.errors[algo] = f"failed to load: {exc}"[:300]

        if os.path.exists(config.MODEL_REPORT_PATH):
            try:
                with open(config.MODEL_REPORT_PATH, "r", encoding="utf-8") as fh:
                    self.report = json.load(fh)
            except (OSError, ValueError):
                self.report = {}
        best = self.report.get("best_model_by_validation")
        if best in self.models:
            self.default_algorithm = best
        elif self.models:
            self.default_algorithm = next(iter(self.models))
        else:
            self.default_algorithm = None

    # ---------------------------------------------------------------- queries
    def available(self) -> List[dict]:
        out = []
        for algo in config.MODEL_FILES:
            m = self.models.get(algo)
            entry = {"id": algo, "name": DISPLAY_NAMES[algo], "available": m is not None,
                     "error": self.errors.get(algo)}
            if m:
                metrics = m.get("metrics") or {}
                entry.update(
                    classes=m["classes"],
                    provenance_status=m.get("provenance_status", "unknown"),
                    data_sources=m.get("data_sources", []),
                    trained_at=m.get("trained_at"),
                    # Only metrics produced by the evaluation in the notebook are exposed.
                    validation_macro_f1=(metrics.get("validation") or {}).get("macro_f1"),
                    test_macro_f1=(metrics.get("test") or {}).get("macro_f1"),
                    test_accuracy=(metrics.get("test") or {}).get("accuracy"),
                )
            out.append(entry)
        return out

    def resolve(self, algorithm: Optional[str]) -> Optional[str]:
        if algorithm in self.models:
            return algorithm
        return self.default_algorithm

    def predict(self, text: str, algorithm: Optional[str] = None,
                session_aliases: Optional[Dict[str, str]] = None) -> dict:
        algo = self.resolve(algorithm)
        model_text = normalise_for_model(text, session_aliases)
        if algo is None or not model_text:
            return {"algorithm": algo, "intent": None, "confidence": 0.0, "probabilities": {},
                    "model_text": model_text, "confident": False}
        art = self.models[algo]
        pipe = art["pipeline"]
        classes = art["classes"]
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba([model_text])[0]
            confident = float(probs.max()) >= config.ML_CONFIDENCE_THRESHOLD
        else:
            # LinearSVC has no probabilities; a softmax over decision scores gives a
            # comparable 0..1 confidence (documented as an approximation).
            scores = np.atleast_1d(pipe.decision_function([model_text])[0]).astype(float)
            if scores.size == 1:  # binary case
                scores = np.array([-scores[0], scores[0]])
            # One-vs-rest SVM: a positive margin means "inside this class".
            confident = float(scores.max()) > 0.0
            scores = scores - scores.max()
            probs = np.exp(scores) / np.exp(scores).sum()
        best = int(np.argmax(probs))
        return {
            "algorithm": algo,
            "intent": classes[best],
            "confidence": float(round(probs[best], 4)),
            "confident": bool(confident),
            "probabilities": {c: float(round(p, 4)) for c, p in zip(classes, probs)},
            "model_text": model_text,
        }

    def predict_all(self, text: str) -> Dict[str, dict]:
        return {algo: self.predict(text, algo) for algo in self.models}


REGISTRY = IntentModelRegistry()
