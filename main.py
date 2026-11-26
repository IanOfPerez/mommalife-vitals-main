"""MommaLife Vitals - maternal risk prediction API (FastAPI).

This service performs the risk calculation documented in the MommaLife study:

    P(Y=k|x) = exp(z_k) / sum_j exp(z_j)      (softmax)
    z_k = b_k + sum_j c_kj * (x_j - mean_j) / scale_j

over the six maternal health indicators (age, systolic and diastolic blood
pressure, blood sugar, body temperature, heart rate), followed by the
rule-based safety overrides (critical readings force High; elevated readings
floor a Low result at Moderate).  The model artifact (``model.json``) is
produced by ``training/export_model.py`` from the UCI Maternal Health Risk
dataset and the same pipeline used in the study's Colab notebook.

Division of responsibility (see the project readme):

* **this API does the calculation** - the Flutter web admin and the mobile
  app call ``POST /predict`` whenever a vitals log is saved;
* **Firebase stores the data** - the prediction returned here is written
  into the vitals document in Firestore by the app, so the clinic can
  always re-read it offline;
* if the API is unreachable the apps fall back to the local rule-based
  ``RiskAssessmentService`` in ``lib/core/services/risk_assessment_service.dart``,
  so a log can always be saved.

Run locally:
    fastapi dev main.py            # or: uvicorn main:app --reload

Deploy on Render:
    build : pip install -r requirements.txt
    start : uvicorn main:app --host 0.0.0.0 --port $PORT
"""

from __future__ import annotations

import os
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from risk_model import (
    MMOL_L_TO_MG_DL,
    ACTIONS,
    RISK_LABELS,
    RiskModel,
    VitalReadings,
    celsius_to_fahrenheit,
)

SERVICE_NAME = "MommaLife Vitals - Risk Prediction API"
SERVICE_VERSION = "1.0.0"

#: CORS: allow every origin by default so the Flutter web build (any host)
#: and the mobile app can call the API.  Set ALLOWED_ORIGINS to a
#: comma-separated list to lock it down, e.g.
#: ALLOWED_ORIGINS="https://mommalife.web.app,http://localhost:8000"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]

#: Batch endpoint cap - keeps a single request well under Render's limits.
MAX_BATCH_SIZE = 500

app = FastAPI(
    title=SERVICE_NAME,
    version=SERVICE_VERSION,
    description=(
        "Multinomial logistic-regression maternal risk prediction for the "
        "MommaLife system. P(Y=k|x) = softmax(z_k) over the six indicators, "
        "with rule-based safety overrides (systolic >= 140, diastolic >= 90, "
        "temperature >= 100.4F, blood sugar >= 180 mg/dL force High)."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Loaded once at import time; Render keeps a single process per instance.
model = RiskModel.load()


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class VitalInput(BaseModel):
    """A maternal vitals reading - mirrors the app's vitals form."""

    age: int = Field(..., ge=10, le=60, description="Maternal age in years")
    bp_systolic: int = Field(..., ge=60, le=250, description="Systolic BP, mmHg")
    bp_diastolic: int = Field(..., ge=30, le=150, description="Diastolic BP, mmHg")
    blood_sugar_mgdl: Optional[float] = Field(
        None, ge=0, le=600, description="Blood sugar in mg/dL"
    )
    blood_sugar_mmol: Optional[float] = Field(
        None, ge=0, le=33.3, description="Alternative: blood sugar in mmol/L"
    )
    body_temp: float = Field(
        ..., ge=30, le=130, description="Body temperature (see temperature_unit)"
    )
    temperature_unit: Literal["F", "C"] = Field(
        "F", description="Unit of body_temp; converted to Fahrenheit internally"
    )
    heart_rate: Optional[int] = Field(
        None, ge=30, le=220, description="Maternal heart rate, bpm"
    )
    weight_kg: Optional[float] = Field(
        None, ge=20, le=300, description="Weight in kg (recorded, not modelled)"
    )


class BatchInput(BaseModel):
    items: List[VitalInput] = Field(
        ..., max_length=MAX_BATCH_SIZE, description="Readings to score"
    )


class BatchOutput(BaseModel):
    count: int
    predictions: List[dict]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", tags=["meta"])
def root() -> dict:
    """Service info: name, version and the loaded model identity."""
    return {
        "service": SERVICE_NAME,
        "version": SERVICE_VERSION,
        "docs": "/docs",
        "health": "/health",
        "endpoints": {"single": "/predict", "batch": "/predict/batch"},
        "model": model.spec.get("name"),
        "model_version": model.spec.get("version"),
    }


@app.get("/health", tags=["meta"])
def health() -> dict:
    """Liveness probe (Render health check path)."""
    if not model.spec:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {
        "status": "ok",
        "model": model.spec.get("name"),
        "model_version": model.spec.get("version"),
        "algorithm": model.spec.get("algorithm"),
        "accuracy": model.spec.get("metrics", {}).get("accuracy"),
    }


def _readings_from(payload: VitalInput) -> VitalReadings:
    """Validate units and build the model input."""
    if payload.temperature_unit == "C":
        temp_f = celsius_to_fahrenheit(payload.body_temp)
    else:
        temp_f = payload.body_temp

    if not 80.0 <= temp_f <= 125.0:
        raise HTTPException(
            status_code=422,
            detail=f"body_temp {payload.body_temp}{payload.temperature_unit} "
            f"({temp_f:.1f}F) is outside the plausible range 80-125F",
        )

    if payload.blood_sugar_mmol is not None:
        sugar = payload.blood_sugar_mmol * MMOL_L_TO_MG_DL
    elif payload.blood_sugar_mgdl is not None:
        sugar = payload.blood_sugar_mgdl
    else:
        # Neither sugar reading supplied - impute the training mean so the
        # sugar axis stays neutral.
        sugar = model.imputation.get("blood_sugar_mgdl", 90.0)

    return VitalReadings(
        age=payload.age,
        bp_systolic=payload.bp_systolic,
        bp_diastolic=payload.bp_diastolic,
        blood_sugar_mgdl=sugar,
        body_temp_f=round(temp_f, 2),
        heart_rate=payload.heart_rate,
        weight_kg=payload.weight_kg,
    )


@app.post("/predict", tags=["prediction"])
def predict(payload: VitalInput) -> dict:
    """Score one vitals reading.

    Returns the three class probabilities, the model's predicted class, the
    final risk level after the rule-based layer, the recommended action, the
    per-metric labels and any override applied.  The app stores this payload
    (under `prediction`) in the vitals document in Firestore.
    """
    if not model.spec:
        raise HTTPException(status_code=503, detail="model not loaded")
    return model.assess(_readings_from(payload))


@app.post("/predict/batch", tags=["prediction"])
def predict_batch(payload: BatchInput) -> BatchOutput:
    """Score up to 500 readings in one call (e.g. re-assess stored logs)."""
    if not model.spec:
        raise HTTPException(status_code=503, detail="model not loaded")
    if not payload.items:
        raise HTTPException(status_code=422, detail="items must not be empty")
    predictions = [model.assess(_readings_from(item)) for item in payload.items]
    return BatchOutput(count=len(predictions), predictions=predictions)


@app.get("/model", tags=["meta"])
def model_info() -> dict:
    """The loaded model artifact (coefficients, thresholds, dataset stats)."""
    return model.spec


@app.get("/actions", tags=["meta"])
def actions() -> dict:
    """Risk labels, recommended actions, and rule thresholds."""
    return {
        "risk_labels": RISK_LABELS,
        "recommended_actions": ACTIONS,
        "rule_overrides": model.spec.get("rule_overrides", {}),
    }
