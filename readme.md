# MommaLife Vitals — Maternal Risk Prediction API

FastAPI service that performs the maternal risk calculation for the
MommaLife system. The web admin and the mobile app send vitals here to get
the prediction; Firebase (Firestore) stays the system of record and stores
the returned prediction with each vitals log.

## Model

The service implements the multinomial logistic regression documented in the
study and trained in `training/MommaLife_risk_model_training.ipynb`:

```
P(Y=k|x) = exp(z_k) / Σ_j exp(z_j)          (softmax)

z_k = b_k + Σ_j c_kj * (x_j - mean_j) / scale_j
```

The six inputs are maternal age, systolic blood pressure, diastolic blood
pressure, blood sugar, body temperature, and heart rate. The scaler
parameters, one coefficient vector per class, and the intercepts live in
`model.json`, which is produced by `training/export_model.py`.

| Metric | Value |
|--------|-------|
| Test accuracy | 0.670 |
| 5-fold CV accuracy | 0.661 ± 0.007 |
| Macro-F1 | 0.567 |
| High-risk recall | 0.565 |
| Moderate-risk recall | 0.190 |

The model is a screening aid, not a diagnosis. A rule-based layer runs after
the model:

- **Critical** — systolic ≥ 140 mmHg, diastolic ≥ 90 mmHg, temperature
  ≥ 100.4 °F, or blood sugar ≥ 180 mg/dL → **High**, regardless of the model.
- **Elevated** — systolic ≥ 130 mmHg, diastolic ≥ 85 mmHg, blood sugar
  ≥ 126 mg/dL, or temperature ≥ 99.5 °F → a Low result is raised to
  **Moderate**.

### Units

- Blood pressure: mmHg
- Blood sugar: mg/dL (`blood_sugar_mmol` accepted, converted with ×18.0182)
- Temperature: Fahrenheit by default (`temperature_unit: "C"` converts server-side)
- Heart rate: bpm
- Age: years

The model was trained on blood sugar in **mmol/L**; the API converts mg/dL
back to mmol/L before standardization. The rule thresholds are in **mg/dL**.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # first time only
pip install -r requirements.txt
fastapi dev main.py
```

- Server: http://127.0.0.1:8000
- Interactive docs: http://127.0.0.1:8000/docs

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/` | Service + model info |
| GET | `/health` | Health probe (Render health check path) |
| GET | `/model` | Loaded model artifact (scaler, coefficients, metrics) |
| GET | `/actions` | Risk labels, recommended actions, rule thresholds |
| POST | `/predict` | Score one vitals reading |
| POST | `/predict/batch` | Score up to 500 readings in one call |

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'content-type: application/json' \
  -d '{"age": 28, "bp_systolic": 118, "bp_diastolic": 76,
       "blood_sugar_mgdl": 95, "body_temp": 98.6, "heart_rate": 72}'
```

```json
{
  "risk_level": "low",
  "risk_label": "Low",
  "predicted_level": "low",
  "predicted_label": "Low",
  "probability": 0.7466,
  "probabilities": {"low": 0.7466, "medium": 0.2087, "high": 0.0447},
  "linear_scores": {"low": 1.363, "medium": 0.0885, "high": -1.4515},
  "recommended_action": "Continue routine prenatal care",
  "labels": {"bloodPressure": "Normal", "bloodSugar": "Normal",
             "temperature": "Normal", "heartRate": "Normal"},
  "overrides": {"critical": [], "elevated": []},
  "overridden": false,
  "model": {"name": "mommalife_maternal_risk_mlr", "version": "2.0.0",
            "algorithm": "multinomial_logistic_regression"}
}
```

- `predicted_level` is the model's own class (highest softmax probability).
- `risk_level` is the final class after the rule layer.
- `overridden` is `true` when the rules changed the model's answer.
- `probabilities` always contains all three classes.

Out-of-range readings are rejected with HTTP 422.

## Reproducing the model

```bash
python training/export_model.py   # rebuild model.json from the dataset
python test_prediction.py         # 8 checks (math, Table 9, HTTP contract)
python score_health_log.py        # score the clinic dump with the model
```

| File | Purpose |
|------|---------|
| `data/maternal_health_risk.csv` | UCI Maternal Health Risk dataset (1,014 rows) |
| `training/MommaLife_risk_model_training.ipynb` | The study's Colab notebook |
| `training/export_model.py` | Reproduces the notebook and writes `model.json` |
| `model.json` | Committed artifact used by the API at runtime |

Data preparation, as implemented in both the notebook and the export script:

1. 1,014 raw records.
2. 562 exact duplicate rows removed before splitting (prevents leakage).
3. 1 record with an implausible heart rate (7 bpm) removed.
4. 451 clean records: 233 Low, 106 Moderate, 112 High.
5. Stratified 80:20 split: 360 training / 91 testing.
6. `StandardScaler` fitted on the training set only.
7. Multinomial logistic regression.

Dataset: Ahmed, M. (2020). *Maternal Health Risk* [Dataset]. UCI Machine
Learning Repository. DOI 10.24432/C5DP5D. CC BY 4.0.

### Sample clinic dump

`mommalife_dummy_data.sql` is synthetic test data generated for development.
It uses placeholder emails (`@example.com`) and password hashes
(`DUMMYHASHREPLACE`); no real patient records are included.

## Integration status

The API is complete and tested. The Flutter client in this repository
currently computes its risk locally with `RiskAssessmentService`, a
rule-based fallback. To use this service, the app's vitals save flow must
call `POST /predict` and store the returned prediction in the vitals
document. That is the remaining integration step.

## Deploy on Render

`render.yaml` is included, so Render can import the repo as a Blueprint:

- **Build:** `pip install -r requirements.txt`
- **Start:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Health check:** `/health`

CORS allows every origin by default; set `ALLOWED_ORIGINS`
(comma-separated) to lock it down.
