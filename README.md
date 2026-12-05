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

Open **http://localhost:8000** in Chrome or Edge (needed for browser voice input). On first visit choose a language.

Optional – multilingual Whisper speech recognition: create a file `.env` next to `app.py` containing
`GROQ_API_KEY=your_key`. Without it the kiosk offers browser speech recognition only (and says so in Settings).
The key stays on the server.

## What the kiosk does

| Feature | Notes |
|---|---|
| Language picker on entry + Settings | Whole UI switches instantly; order, chat and preparation are kept |
| WhatsApp-style Coffee Assistant | Left/right bubbles, timestamps, mic + send, "Correct me" link under replies |
| Kiosk screens | Home → Menu → Customise → Order summary → Payment (simulated) → Preparation animation |
| Price-based recommendations | "coffee below RM10", "bawah RM8", "10块以内" – numeric filter on the KB, **3 products per page** with < > |
| Settings (top-left ⚙) | Language · speech engine (only working ones) · intent algorithm (NB / LR / Linear SVM) · light/dark · voice replies |
| Coffee preparation animation | Starts only after payment confirmation; derived from the start time, so theme/language/settings changes, navigation and page refresh never restart it |
| Real voice recording | Live waveform from the microphone, Stop button, clear status and error messages |
| Human corrections | Stored with consent for review; nothing is learned automatically |

Technical NLP details are not shown to customers. Developers can use `http://localhost:8000/docs`
(`/api/predict_intent` compares all three models) or `POST /api/chat?debug=true`.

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
