"""
ChatCoffee - Malay-English (Rojak) coffee kiosk chatbot (BMDS2123 NLP, Topic 4).

Run:   pip install -r requirements.txt
       python app.py            -> http://localhost:8000

This file only defines the web API. The NLP logic lives in the chatcoffee/ package:
    preprocess.py  slots.py  knowledge_base.py  intent_models.py
    dialogue.py    nlg.py    sentiment.py       corrections.py   speech.py
"""

from __future__ import annotations

import os
from collections import OrderedDict
from threading import Lock
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chatcoffee import config, dialogue
from chatcoffee.corrections import save_correction
from chatcoffee.intent_models import REGISTRY
from chatcoffee.knowledge_base import KB
from chatcoffee.preprocess import reload_approved_aliases
from chatcoffee import speech

DEBUG = os.environ.get("CHATCOFFEE_DEBUG", "0") == "1"

app = FastAPI(title="ChatCoffee Kiosk API", version="4.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")

# --------------------------------------------------------------------------- sessions
# The server keeps the authoritative dialogue state per kiosk session. Every full page load
# (browser refresh) and the in-app home/reset action start a NEW customer session: the
# browser creates a new session id and asks the server to delete the previous one
# (POST /api/session/reset), so an old conversation or order can never be restored.
_SESSIONS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_SESSIONS_LOCK = Lock()
MAX_SESSIONS = 500


def get_state(session_id: str, client_state: Optional[dict]) -> dict:
    sid = (session_id or "default")[:64]
    with _SESSIONS_LOCK:
        if sid in _SESSIONS:
            _SESSIONS.move_to_end(sid)
            state = _SESSIONS[sid]
            dialogue.update_status(state)
            return state
        state = dialogue.sanitize_state(client_state)
        _SESSIONS[sid] = state
        while len(_SESSIONS) > MAX_SESSIONS:
            _SESSIONS.popitem(last=False)
        return state


def lang_or_default(lang: Optional[str]) -> str:
    return lang if lang in config.SUPPORTED_UI_LANGS else "en"


# --------------------------------------------------------------------------- schemas
class ChatRequest(BaseModel):
    message: str = Field("", max_length=config.MAX_UTTERANCE_CHARS)   # raw customer input, never rewritten
    session_id: str = "default"
    state: Optional[Dict[str, Any]] = None
    ui_lang: str = "en"          # language of the interface and the assistant's reply only
    algorithm: Optional[str] = None
    input_mode: str = "typed"    # "typed" | "voice" | "suggestion"


class SessionResetRequest(BaseModel):
    session_id: str = Field(..., max_length=64)


class OrderRequest(BaseModel):
    session_id: str = "default"
    state: Optional[Dict[str, Any]] = None
    action: str
    payload: Dict[str, Any] = {}


class CorrectionRequest(BaseModel):
    utterance: str = Field(..., max_length=config.MAX_UTTERANCE_CHARS)
    predicted_intent: Optional[str] = None
    corrected_intent: Optional[str] = None
    predicted_slots: Optional[Dict[str, Any]] = None
    corrected_slots: Optional[Dict[str, Any]] = None
    algorithm: Optional[str] = None
    ui_lang: str = "en"
    consent: bool = False
    comment: str = Field("", max_length=300)


class TTSRequest(BaseModel):
    text: str = Field(..., max_length=1200)
    lang: str = "en"


class PredictRequest(BaseModel):
    text: str = Field(..., max_length=config.MAX_UTTERANCE_CHARS)
    algorithm: Optional[str] = None


# --------------------------------------------------------------------------- pages
@app.get("/", response_class=HTMLResponse)
def index() -> Response:
    return FileResponse(config.INDEX_HTML, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "kb_items": len(KB.rows),
        "kb_families": len(KB.families),
        "models_loaded": list(REGISTRY.models),
        "model_errors": REGISTRY.errors,
        "default_algorithm": REGISTRY.default_algorithm,
        "stt_engines": speech.stt_engines(),
    }


@app.get("/api/config")
def kiosk_config() -> dict:
    lo, hi = KB.price_range()
    return {
        "algorithms": REGISTRY.available(),
        "default_algorithm": REGISTRY.default_algorithm,
        "stt_engines": speech.stt_engines(),
        "max_cups": config.MAX_CUPS_PER_ORDER,
        "prep_seconds": config.PREPARATION_SECONDS,
        "price_range": [lo, hi],
        "ui_langs": list(config.SUPPORTED_UI_LANGS),
    }


# --------------------------------------------------------------------------- knowledge base
@app.get("/api/menu")
def menu(temperature: Optional[str] = None, group: Optional[str] = None) -> dict:
    temperature = temperature if temperature in ("Hot", "Iced") else None
    group = group if group in ("coffee", "tea", "malt") else None
    return {"items": KB.menu(temperature=temperature, group=group)}


_ALLOWED_RECO_MODES = {
    "signature", "beginner", "simple", "cheapest", "most_expensive",
    "strong_caffeine", "mild_sweet", "refreshing", "warming",
    "low_sugar", "low_calorie", "low_caffeine",
}


@app.get("/api/recommend")
def recommend(max_price: Optional[float] = Query(None, gt=0, lt=1000), max_inclusive: bool = False,
              min_price: Optional[float] = Query(None, ge=0, lt=1000), min_inclusive: bool = False,
              group: Optional[str] = None, temperature: Optional[str] = None,
              lactose_free: bool = False, low_sugar: bool = False,
              low_calorie: bool = False, low_caffeine: bool = False,
              gluten_free: bool = False, reco_mode: Optional[str] = None) -> dict:
    flt = {"max_price": max_price, "max_inclusive": max_inclusive, "min_price": min_price,
           "min_inclusive": min_inclusive, "group": group if group in ("coffee", "tea", "malt") else "all",
           "temperature": temperature if temperature in ("Hot", "Iced") else None,
           "lactose_free": lactose_free, "low_sugar": low_sugar,
           "low_calorie": low_calorie, "low_caffeine": low_caffeine,
           "gluten_free": gluten_free,
           "reco_mode": reco_mode if reco_mode in _ALLOWED_RECO_MODES else None}
    return {"filter": flt, "items": KB.recommend(**flt)}


# --------------------------------------------------------------------------- chatbot
@app.post("/api/chat")
def chat(req: ChatRequest, debug: bool = False) -> dict:
    state = get_state(req.session_id, req.state)
    # The customer's message is processed as given. For speech transcripts only, Kopitiam
    # phonetic fixes ("copy oh" -> "kopi o") are applied to a separate NLP copy.
    nlp_text = speech.apply_phonetic_fixes(req.message)[0] if req.input_mode == "voice" else None
    result = dialogue.handle_message(req.message, state, req.algorithm, nlp_text=nlp_text)
    result["ui_lang"] = lang_or_default(req.ui_lang)
    result["server_time"] = dialogue.now_ms()
    result["state"] = state
    if not (DEBUG or debug):
        # Technical NLP details are kept out of the customer UI; use ?debug=true or
        # CHATCOFFEE_DEBUG=1 (developer facility) to receive them.
        result["debug"] = None
    return result


@app.post("/api/session/reset")
def session_reset(req: SessionResetRequest) -> dict:
    """Forget a customer session (chat-related dialogue state, order, payment and preparation)."""
    with _SESSIONS_LOCK:
        existed = _SESSIONS.pop(req.session_id[:64], None) is not None
    return {"status": "reset", "existed": existed}


@app.post("/api/order")
def order_action(req: OrderRequest) -> dict:
    state = get_state(req.session_id, req.state)
    state, notices = dialogue.apply_action(state, req.action, req.payload or {})
    return {"state": state, "notices": notices, "server_time": dialogue.now_ms()}


@app.post("/api/corrections")
def corrections(req: CorrectionRequest) -> JSONResponse:
    try:
        record = save_correction(req.utterance, req.predicted_intent, req.corrected_intent, req.predicted_slots,
                                 req.corrected_slots, req.algorithm, lang_or_default(req.ui_lang), req.consent,
                                 req.comment)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"status": "error", "code": str(exc)})
    return JSONResponse({"status": "saved", "id": record["id"]})


# --------------------------------------------------------------------------- speech
@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), engine: str = Form("whisper_multitrack"), lang: str = Form("")) -> JSONResponse:
    # `lang` is accepted for older clients but deliberately ignored: the interface language must not
    # decide how the customer's speech is recognised.
    if engine not in ("whisper_multitrack", "whisper_auto"):
        return JSONResponse(status_code=400, content={"status": "error", "code": "unknown_engine"})
    audio = await file.read()
    result = await speech.transcribe(audio, file.filename or "speech.webm", file.content_type or "audio/webm", engine)
    status = 200 if result["status"] in ("success", "empty") else (503 if result.get("code") == "no_key" else 502)
    return JSONResponse(status_code=status, content=result)


@app.post("/api/tts")
async def tts(req: TTSRequest) -> Response:
    audio, info = await speech.synthesize(req.text, lang_or_default(req.lang))
    if audio is None:
        return JSONResponse(status_code=503, content={"status": "error", "message": info})
    return Response(content=audio, media_type="audio/mpeg", headers={"X-Voice": info})


# --------------------------------------------------------------------------- developer tools
@app.post("/api/predict_intent")
def predict_intent(req: PredictRequest) -> dict:
    """Developer facility: raw predictions of all three models + the full NLP analysis."""
    tmp_state = dialogue.new_state()
    analysis = dialogue.analyse(req.text, tmp_state, req.algorithm)
    intent, source = dialogue.decide_intent(analysis, tmp_state)
    return {
        "text": req.text,
        "normalised": analysis["norm"],
        "normalisation_rules": analysis["normalisation"],
        "final_intent": intent,
        "intent_source": source,
        "selected_model": analysis["ml"],
        "all_models": REGISTRY.predict_all(req.text),
        "slots": analysis["slots"], "family": analysis["family"], "quantity": analysis["quantity"],
        "budget": analysis["budget"], "category": analysis["category"], "language": analysis["language"],
        "tone": analysis["tone"], "sentiment": analysis["sentiment"],
        "cues": {k: v for k, v in analysis["cues"].items() if v},
    }


@app.get("/api/debug/session/{session_id}")
def debug_session(session_id: str) -> JSONResponse:
    if not DEBUG:
        return JSONResponse(status_code=403, content={"error": "Set CHATCOFFEE_DEBUG=1 to enable"})
    return JSONResponse(_SESSIONS.get(session_id) or {})


@app.post("/api/admin/reload")
def reload_models() -> JSONResponse:
    if not DEBUG:
        return JSONResponse(status_code=403, content={"error": "Set CHATCOFFEE_DEBUG=1 to enable"})
    REGISTRY.load()
    return JSONResponse({"models": list(REGISTRY.models), "approved_aliases": reload_approved_aliases()})


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    print(f"ChatCoffee running on http://localhost:{port}")
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
