# Models

| File | Algorithm |
|---|---|
| `intent_naive_bayes.joblib` | Multinomial Naive Bayes |
| `intent_logistic_regression.joblib` | Logistic Regression |
| `intent_linear_svm.joblib` | Linear SVM |
| `model_report.json` | Metrics of the training run + the best model by validation macro-F1 (kiosk default) |
| `reports/*.png` | Class distribution, confusion matrices, comparison chart from the same run |

**Current files are INTERIM development models** (`"interim": true`, `"provenance_status": "unverified"`):
they were produced by running the notebook with `CHATCOFFEE_INTERIM=1` on the legacy `coffee-rojak.csv`,
whose origin cannot be verified. Do not use these numbers or charts in the report.
Replace all files here with the output of the notebook after training on verified data
(see `../docs/DATASET_PROVENANCE.md`), then restart `python app.py`.
