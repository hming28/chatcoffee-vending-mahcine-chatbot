"""ChatCoffee NLP package.

Modules
-------
config          File paths and tunable constants.
preprocess      Text cleaning, context-aware Rojak alias normalisation, language detection.
slots           Entity / slot extraction (drink, temperature, sweetness, milk, quantity, budget).
knowledge_base  Coffee menu knowledge base: lookup, customisation options, recommendations.
intent_models   Loads the three trained classifiers (NB / LR / Linear SVM) and switches between them.
sentiment       Text-based tone and sentiment (NOT vocal tone - see docs/NLP_METHODS.md).
nlg             Response templates in English, Bahasa Melayu and Simplified Chinese.
dialogue        Dialogue State Tracking (DST) and the response policy.
corrections     Human-in-the-loop corrections and alias suggestions (stored for review).
speech          Speech-to-text (Groq Whisper) and text-to-speech helpers.
"""
