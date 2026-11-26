"""MommaLife maternal-risk prediction model (multinomial logistic regression).

Implements the model documented in the study:

    P(Y = k | x) = exp(z_k) / sum_j exp(z_j)          (softmax)

    z_k = b_k + sum_j c_kj * (x_j - mean_j) / scale_j

where ``k`` is one of the three risk classes (Low, Moderate, High), ``b_k`` is
the class intercept, ``c_kj`` the learned coefficients and ``x_j`` the six
maternal health readings: age, systolic and diastolic blood pressure, blood
sugar, body temperature and heart rate.

The scaler parameters, coefficients and intercepts live in ``model.json``,
which is produced by ``training/export_model.py`` from the study dataset and
the same pipeline used in ``training/MommaLife_risk_model_training.ipynb``.

On top of the model output the module applies:

* **rule-based safety overrides** - critical readings (systolic >= 140 mmHg,
  diastolic >= 90 mmHg, temperature >= 100.4 F, blood sugar >= 180 mg/dL)
  force a High classification regardless of the model probability, and
  elevated readings floor a Low result at Moderate.

Units
-----
The model was trained on blood sugar in **mmol/L**. The API accepts mg/dL or
mmol/L and stores mg/dL internally, so the value is converted back to mmol/L
before standardization. The rule thresholds are expressed in **mg/dL**.

This module is dependency-free (standard library only), so the same logic
runs identically on a laptop and on Render.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

MODEL_PATH = Path(__file__).with_name("model.json")

# --- Blood sugar units ----------------------------------------------------
#: mg/dL per mmol/L (the model and dataset use mmol/L; the app stores mg/dL).
MMOL_L_TO_MG_DL = 18.0182

# --- Documented recommended actions (Table 8) -----------------------------
ACTIONS: Dict[str, str] = {
    "low": "Continue routine prenatal care",
    "medium": "Increase monitoring and schedule follow-up",
    "high": "Immediate referral or urgent intervention",
}

#: Human-readable labels for each risk band.
RISK_LABELS: Dict[str, str] = {
    "low": "Low",
    "medium": "Moderate",
    "high": "High",
}

# --- Rule-based safety thresholds ------------------------------------------
CRITICAL_SYSTOLIC = 140          # mmHg
CRITICAL_DIASTOLIC = 90          # mmHg
CRITICAL_TEMP_F = 100.4          # degrees Fahrenheit
CRITICAL_BLOOD_SUGAR = 180       # mg/dL

ELEVATED_SYSTOLIC = 130          # mmHg
ELEVATED_DIASTOLIC = 85          # mmHg
ELEVATED_BLOOD_SUGAR = 126       # mg/dL
ELEVATED_TEMP_F = 99.5           # degrees Fahrenheit


def softmax(scores: List[float]) -> List[float]:
    """Numerically stable softmax over a list of class scores."""
    if not scores:
        raise ValueError("softmax requires at least one score")
    largest = max(scores)
    exps = [math.exp(score - largest) for score in scores]
    total = sum(exps)
    return [value / total for value in exps]


def celsius_to_fahrenheit(celsius: float) -> float:
    return celsius * 9.0 / 5.0 + 32.0


def mgdl_to_mmol(mgdl: float) -> float:
    return mgdl / MMOL_L_TO_MG_DL


@dataclass(frozen=True)
class VitalReadings:
    """A single maternal vitals reading (the model's input)."""

    age: int
    bp_systolic: int
    bp_diastolic: int
    blood_sugar_mgdl: float
    body_temp_f: float
    heart_rate: Optional[int] = None
    weight_kg: Optional[float] = None


class RiskModel:
    """Multinomial logistic-regression model loaded from ``model.json``."""

    def __init__(self, spec: Dict[str, Any]) -> None:
        self.spec = spec
        self.classes: List[str] = list(spec["classes"])
        self.class_labels: Dict[str, str] = dict(spec["class_labels"])
        self.mean: List[float] = [float(v) for v in spec["scaler"]["mean"]]
        self.scale: List[float] = [float(v) for v in spec["scaler"]["scale"]]
        self.coefficients: Dict[str, List[float]] = {
            cls: [float(v) for v in values]
            for cls, values in spec["coefficients"].items()
        }
        self.intercepts: Dict[str, float] = {
            cls: float(value) for cls, value in spec["intercepts"].items()
        }
        self.imputation: Dict[str, float] = {
            key: float(value) for key, value in spec.get("imputation", {}).items()
        }

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "RiskModel":
        """Load the model artifact; fail loudly if it is missing."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run 'python training/export_model.py' to rebuild it."
            )
        with path.open(encoding="utf-8") as fh:
            return cls(json.load(fh))

    # -- scoring -----------------------------------------------------------

    def _feature_vector(self, readings: VitalReadings) -> List[float]:
        """Raw feature vector in the units the scaler was fitted on."""
        age = readings.age if readings.age > 0 else self.imputation.get("age", 31)
        heart_rate = (
            readings.heart_rate
            if readings.heart_rate is not None
            else self.imputation.get("heart_rate", 78)
        )
        return [
            float(age),
            float(readings.bp_systolic),
            float(readings.bp_diastolic),
            mgdl_to_mmol(readings.blood_sugar_mgdl),
            float(readings.body_temp_f),
            float(heart_rate),
        ]

    def standardize(self, readings: VitalReadings) -> List[float]:
        """Apply the training scaler to the six indicators."""
        raw = self._feature_vector(readings)
        return [
            (value - mean) / scale
            for value, mean, scale in zip(raw, self.mean, self.scale)
        ]

    def z_scores(self, readings: VitalReadings) -> Dict[str, float]:
        """Linear score ``z_k`` for each risk class."""
        standardized = self.standardize(readings)
        return {
            cls: self.intercepts[cls]
            + sum(
                coefficient * value
                for coefficient, value in zip(
                    self.coefficients[cls], standardized
                )
            )
            for cls in self.classes
        }

    def predict_proba(self, readings: VitalReadings) -> Dict[str, float]:
        """Class probabilities from the softmax of the three scores."""
        scores = self.z_scores(readings)
        probabilities = softmax([scores[cls] for cls in self.classes])
        return dict(zip(self.classes, probabilities))

    def assess(self, readings: VitalReadings) -> Dict[str, Any]:
        """Run the full prediction for one reading.

        Returns the three class probabilities, the model's predicted class,
        the final risk level after the rule layer, and the recommended action.
        """
        probabilities = self.predict_proba(readings)
        predicted = max(self.classes, key=lambda cls: probabilities[cls])

        labels = metric_labels(readings)
        critical = critical_flags(readings)
        elevated = elevated_flags(readings)

        risk_level = predicted
        if critical:
            risk_level = "high"
        elif risk_level == "low" and elevated:
            risk_level = "medium"

        # Round only for the API payload. The raw softmax values are already
        # normalized, so no adjustment is applied here.
        rounded = {cls: round(value, 4) for cls, value in probabilities.items()}

        return {
            "risk_level": risk_level,
            "risk_label": self.class_labels[risk_level],
            "predicted_level": predicted,
            "predicted_label": self.class_labels[predicted],
            "probability": rounded[predicted],
            "probabilities": rounded,
            "linear_scores": {
                cls: round(score, 4)
                for cls, score in self.z_scores(readings).items()
            },
            "recommended_action": ACTIONS[risk_level],
            "labels": labels,
            "overrides": {"critical": critical, "elevated": elevated},
            "overridden": risk_level != predicted,
            "model": {
                "name": self.spec.get("name", "mommalife_maternal_risk_mlr"),
                "version": self.spec.get("version", "unknown"),
                "algorithm": self.spec.get(
                    "algorithm", "multinomial_logistic_regression"
                ),
            },
            "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }


# --- Rule-based helpers (shared with training/reporting scripts) -----------

def critical_flags(r: VitalReadings) -> list:
    """Documented critical thresholds - each one forces a High result."""
    flags = []
    if r.bp_systolic >= CRITICAL_SYSTOLIC:
        flags.append("systolic_bp")
    if r.bp_diastolic >= CRITICAL_DIASTOLIC:
        flags.append("diastolic_bp")
    if r.body_temp_f >= CRITICAL_TEMP_F:
        flags.append("temperature")
    if r.blood_sugar_mgdl >= CRITICAL_BLOOD_SUGAR:
        flags.append("blood_sugar")
    return flags


def elevated_flags(r: VitalReadings) -> list:
    """Documented elevated thresholds - floor the result at Moderate."""
    flags = []
    if r.bp_systolic >= ELEVATED_SYSTOLIC:
        flags.append("systolic_bp")
    if r.bp_diastolic >= ELEVATED_DIASTOLIC:
        flags.append("diastolic_bp")
    if r.blood_sugar_mgdl >= ELEVATED_BLOOD_SUGAR:
        flags.append("blood_sugar")
    if r.body_temp_f >= ELEVATED_TEMP_F:
        flags.append("temperature")
    return flags


def metric_labels(r: VitalReadings) -> Dict[str, str]:
    """Per-metric labels (Normal / Elevated / High) mirroring the app."""
    if r.bp_systolic >= CRITICAL_SYSTOLIC or r.bp_diastolic >= CRITICAL_DIASTOLIC:
        bp = "High"
    elif r.bp_systolic >= ELEVATED_SYSTOLIC or r.bp_diastolic >= ELEVATED_DIASTOLIC:
        bp = "Elevated"
    else:
        bp = "Normal"

    if r.blood_sugar_mgdl >= CRITICAL_BLOOD_SUGAR:
        bs = "High"
    elif r.blood_sugar_mgdl >= ELEVATED_BLOOD_SUGAR:
        bs = "Elevated"
    else:
        bs = "Normal"

    if r.body_temp_f >= CRITICAL_TEMP_F:
        temp = "Febrile"
    elif r.body_temp_f >= ELEVATED_TEMP_F:
        temp = "Elevated"
    else:
        temp = "Normal"

    if r.heart_rate is None:
        hr = "Not recorded"
    elif r.heart_rate >= 100:
        hr = "High"
    elif r.heart_rate >= 90:
        hr = "Elevated"
    else:
        hr = "Normal"

    return {
        "bloodPressure": bp,
        "bloodSugar": bs,
        "temperature": temp,
        "heartRate": hr,
    }
