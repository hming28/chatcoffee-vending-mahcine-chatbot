# ChatCoffee – Malay–English (Rojak) Coffee Kiosk Chatbot

BMDS2123 Natural Language Processing · Topic 4: Rojak / Mixed-Language Chatbot

A self-service coffee vending kiosk with a WhatsApp-style **Coffee Assistant**. Customers order by voice or
text in English, Bahasa Melayu, Chinese or any mix (*"Boss, nak kopi ais kurang manis"*). The interface is fully
available in **English, Bahasa Melayu and 简体中文**.

## Quick start

```bash
pip install -r requirements.txt
python app.py
```

Open **http://localhost:8000** in Chrome or Edge (needed for browser voice input). Every visit starts at the Mochi
language-selection screen (see "Customer sessions" below).

Optional – multilingual Whisper speech recognition: create a file `.env` next to `app.py` containing
`GROQ_API_KEY=your_key` (the same key as on your Render deployment). Without it the kiosk offers browser speech
recognition only (and says so in Settings) – the browser engine can only recognise ONE language per sentence,
so mixed sentences such as "我要一杯teh kurang manis" need Whisper. The `.env` file is not in Git/the ZIP.
The key stays on the server.

## What the kiosk does

| Feature | Notes |
|---|---|
| Language picker on entry + Settings | Whole UI switches instantly; order, chat and preparation are kept while the customer is using the kiosk |
| WhatsApp-style Coffee Assistant | Left/right bubbles, timestamps, mic + send, "Correct me" link under replies |
| Kiosk screens | Home → Menu → Customise → Order summary → Payment (simulated) → Preparation animation |
| Price-based recommendations | "coffee below RM10", "bawah RM8", "10块以内" – numeric filter on the KB, **3 products per page** with < > |
| Settings (top-left ⚙) | Language · speech engine (only working ones) · intent algorithm (NB / LR / Linear SVM) · light/dark · voice replies |
| Coffee preparation animation | Starts only after payment confirmation; derived from the start time, so theme/language/settings changes and navigation never restart it |
| Coffee preparation sounds | Cup click, grinder/brewing, pouring, milk/ice/sugar, completion chime – one sound per phase, live sound bars, mute + volume |
| Real voice recording | Live waveform from the microphone, Stop button, clear status and error messages |
| Human corrections | Stored with consent for review; nothing is learned automatically |

Technical NLP details are not shown to customers. Developers can use `http://localhost:8000/docs`
(`/api/predict_intent` compares all three models) or `POST /api/chat?debug=true`.

## Customer input, speech language, sessions and sounds

**Original input is never changed.** The chat bubble shows exactly what the customer typed, or the speech
transcript exactly as recognised. Nothing is translated or "corrected" on screen. The NLP pipeline works on
separate copies – `/api/chat` returns them in `input`:

| Field | Example (customer typed `Nk kopi ais krg mns`) |
|---|---|
| `raw_text` | `Nk kopi ais krg mns` (shown in the chat, used by "Correct me") |
| `nlp_text` | same as raw for typed text; for speech: Kopitiam phonetic fixes, e.g. `copy oh` → `kopi o` |
| `normalized_text` | `nak kopi ais kurang manis` (shortform dictionary, internal only) |
| `detected_language` / `predicted_intent` / `extracted_slots` | language mix, intent and slots found by the NLP |

The interface language only changes the screen and the Coffee Assistant's reply language.

**Speech recognition does not follow the interface language.**
* Whisper (server, needs `GROQ_API_KEY`) – recommended for Rojak. The browser no longer sends the UI language.
  The server runs an automatic track plus Malay, English and Chinese tracks and picks the best transcript from
  the audio results only. A forced-language track that *translated* the speech (e.g. Chinese text for English
  speech, or an English sentence that shares almost no words with the automatic track) gets a score penalty.
  If two same-script tracks heard different words with almost the same score, the transcript is put in the
  message box so the customer can check it before sending.
* Browser speech recognition – fallback. The Web Speech API can only listen for one locale at a time and cannot
  detect code-switching automatically. Settings → **Speech input language**: **Auto** (default) listens for the
  language the customer last used (from the NLP language detection of their previous message), otherwise the
  screen language; or choose English (Malaysia) / Bahasa Melayu / 中文. If the browser reports a low confidence,
  the transcript is offered for review instead of being sent.

**Customer sessions.** A browser refresh (F5 / Ctrl+R) or the ChatCoffee logo (home) starts a new customer:
the Mochi language screen opens; chat, order, cart, customisation, payment, preparation and recommendations are
cleared; a new session id is created and the previous server session is deleted (`POST /api/session/reset`).
The chat welcome appears only after a language is chosen. Device settings are kept: theme, algorithm, speech
engine, speech input language, voice replies and sound settings. (Payment is simulated; with real payment
hardware a paid order must not be cancelled by a refresh.)

**Preparation sounds.** Original sounds generated with the Web Audio API (no audio files, no third-party
recordings): cup click → grinder + brewing → pouring → milk pour / ice cubes / spoon stirring → soft steam →
two-note chime when the green "ready" badge appears. Each sound is triggered once when its phase starts (not by
the 200 ms timer), only after payment confirmation (the Confirm payment click unlocks audio). Theme or language
changes and re-rendering never replay a sound. The sound bars and the waves on the machine follow the real audio
output and are hidden when sound is muted, blocked by the browser or unavailable. Mute / volume are on the
preparation screen and saved as a device preference (`localStorage["chatcoffee.sound.v1"]`).

## Project structure

```
app.py                         FastAPI web API (routes only)
index.html                     Kiosk page
static/css/kiosk.css           Styles (light/dark themes via CSS variables)
static/js/i18n.js              All interface text in en / ms / zh
static/js/app.js               UI state, screens, chat, settings
static/js/prep.js              Coffee preparation animation controller
static/js/voice.js             Microphone recording, waveform, speech engines
static/img/                    Home screen photos
chatcoffee/                    NLP package
  preprocess.py                Rojak normalisation (context aware), language identification
  slots.py                     Drink / temperature / sugar / milk / quantity / budget extraction
  knowledge_base.py            Menu KB, customisation options, recommendations
  intent_models.py             Loads and switches the three classifiers
  dialogue.py                  Dialogue state tracking + response policy
  nlg.py                       Replies in English, Malay and Chinese
  sentiment.py                 Text tone and sentiment
  corrections.py               Human corrections and alias suggestions
  speech.py                    Whisper (Groq) speech-to-text, Edge-TTS
models/                        intent_naive_bayes / intent_logistic_regression / intent_linear_svm .joblib + model_report.json
NLP_Datasets/                  Knowledge base, shortform dictionary, datasets (see docs/DATASET_PROVENANCE.md)
ChatCoffee_Intent_Training_3_Algorithms.ipynb   Colab notebook: train & compare NB / LR / Linear SVM
scripts/review_corrections.py  Approve/reject customer corrections and aliases
tests/                         pytest unit + API tests
docs/                          Provenance, data collection, testing plan, NLP methods
```

## Training the three models (Google Colab)

1. Upload `ChatCoffee_Intent_Training_3_Algorithms.ipynb` to Colab and run the first cell; upload this project as a ZIP when asked.
2. Keep `INCLUDE_LEGACY_UNVERIFIED = False`. The notebook downloads MASSIVE (human-localised, CC BY 4.0) and
   loads your team-collected sentences from `NLP_Datasets/collected/`.
3. Run all cells. Download `models/intent_*.joblib` and `models/model_report.json`, put them in `models/`, restart `python app.py`.

> ⚠️ The models currently in `models/` are **interim development models** trained on the legacy dataset whose
> origin cannot be verified. They exist so the kiosk works during development. Retrain before reporting results –
> see `docs/DATASET_PROVENANCE.md`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests for the input / speech-language / session fixes: `python -m pytest -q tests/test_input_session_fixes.py`
(needs `pytest httpx`). Browser checks (Playwright): `python tests/browser_check_fixes.py` with `app.py` running.
Results and the demo script: `docs/FIXES_TEST_RESULTS.md`, `docs/DEMO_REGRESSION_SCRIPT.md`.

Full test plan with actual results and a 2–3 minute demo script: `docs/TESTING_PLAN.md`.

## Reviewing corrections

```bash
python scripts/review_corrections.py --list   # see pending items
python scripts/review_corrections.py          # approve / reject interactively
```

## Notes

* Payment and coffee preparation are **simulated** (no payment gateway, no machine hardware).
* Voice replies use Microsoft Edge-TTS (needs internet) with the browser voice as fallback.
* Licence: MIT (see `LICENSE`). Dataset licences: `docs/DATASET_PROVENANCE.md`.


## Dataset
coffee-rojak.csv
https://huggingface.co/datasets/HorizonMars/malaysian-coffee-ordering-nlu


shortform-dict.json
https://github.com/ZafranYusof/malaysia-manglish-nlp
https://github.com/huseinzol05/Malaya


unified_coffee_kb.csv
https://www.kaggle.com/datasets/starbucks/starbucks-menu
https://github.com/alvations/kopitiam

