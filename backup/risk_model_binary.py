"""MommaLife maternal-risk prediction model.

Implements the supervised-learning predictor documented in the MommaLife
study (see ``readme.md``):

    P(Y=1) = 1 / (1 + e^-z)                      (sigmoid)

    z = b0 + b1*x1 + b2*x2 + ... + b_n*xn       (linear score)

where ``b0`` is the intercept, ``b1..b_n`` the learned Logistic-Regression
coefficients and ``x1..x_n`` the maternal health readings (age, systolic
and diastolic blood pressure, blood sugar, body temperature and heart
rate).  On top of the model score the module applies:

* **Table 11 probability bands** — ``Low`` (< 0.40), ``Moderate``
  (0.40-0.69), ``High`` (>= 0.70) with the documented recommended action;
* **rule-based safety overrides** — critical readings (systolic >= 140
  mmHg, diastolic >= 90 mmHg, temperature >= 100.4 F, blood sugar >= 180
  mg/dL) force a High classification regardless of the model score, and
  elevated readings floor the result at Moderate.

The coefficients live in ``model.json`` so the service can be re-fit
without touching code.  Missing readings are imputed with the population
means stored in the same file (derived from
``mommalife_dummy_data.sql`` - ``health_log``).

This module is dependency-free (standard library only) so the same logic
runs identically on a laptop and on Render.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

MODEL_PATH = Path(__file__).with_name("model.json")

# --- Table 11 probability bands -------------------------------------------
MODERATE_CUT = 0.40
HIGH_CUT = 0.70

# --- Blood sugar units ----------------------------------------------------
#: mg/dL per mmol/L (the clinic dataset records mmol/L; the app stores mg/dL).
MMOL_L_TO_MG_DL = 18.0182

# --- Documented recommended actions (Table 11) -----------------------------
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


def sigmoid(z: float) -> float:
    """Numerically-safe logistic sigmoid ``1 / (1 + e^-z)``.

    The exponent is clamped to +/-60 only to avoid float overflow; the
    clamp never affects clinically realistic inputs (sigmoid(60) is
    already 1.0 to 18 decimal places).
    """
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


def celsius_to_fahrenheit(celsius: float) -> float:
    return celsius * 9.0 / 5.0 + 32.0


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
    """Logistic-Regression risk model loaded from ``model.json``."""

    def __init__(self, spec: Dict[str, Any]) -> None:
        self.spec = spec
        self.coefficients: Dict[str, float] = {
            k: float(v) for k, v in spec["coefficients"].items()
        }
        self.intercept = float(spec["intercept"])
        self.imputation = {k: float(v) for k, v in spec.get("imputation", {}).items()}
        self.thresholds = {
            "moderate": float(spec.get("thresholds", {}).get("moderate", MODERATE_CUT)),
            "high": float(spec.get("thresholds", {}).get("high", HIGH_CUT)),
        }

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "RiskModel":
        """Load the model artifact, falling back to the documented defaults."""
        path = Path(path)
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                return cls(json.load(fh))
        return cls(cls.default_spec())

    @staticmethod
    def default_spec() -> Dict[str, Any]:
        """The coefficients documented in the MommaLife study (Table 10 fit).

        Used when ``model.json`` is missing so the service still boots.
        """
        return {
            "name": "mommalife_maternal_risk_lr",
            "version": "1.0.0-doc",
            "algorithm": "logistic_regression",
            "intercept": -236.1200,
            "coefficients": {
                "age": -0.0910,
                "bp_systolic": 0.0609,
                "bp_diastolic": 0.0372,
                "blood_sugar_mgdl": 0.03041,
                "body_temp_f": 2.3681,
                "heart_rate": -0.1133,
            },
            "imputation": {"age": 31, "heart_rate": 78},
            "thresholds": {"moderate": MODERATE_CUT, "high": HIGH_CUT},
        }

    # -- scoring -----------------------------------------------------------

    def z_score(self, readings: VitalReadings) -> float:
        """Linear score ``z = b0 + b1*x1 + ... + b_n*xn``."""
        c = self.coefficients
        age = readings.age if readings.age > 0 else self.imputation.get("age", 31)
        heart_rate = (
            readings.heart_rate
            if readings.heart_rate is not None
            else self.imputation.get("heart_rate", 78)
        )
        return (
            self.intercept
            + c.get("age", 0.0) * age
            + c.get("bp_systolic", 0.0) * readings.bp_systolic
            + c.get("bp_diastolic", 0.0) * readings.bp_diastolic
            + c.get("blood_sugar_mgdl", 0.0) * readings.blood_sugar_mgdl
            + c.get("body_temp_f", 0.0) * readings.body_temp_f
            + c.get("heart_rate", 0.0) * heart_rate
        )

    def assess(self, readings: VitalReadings) -> Dict[str, Any]:
        """Run the full prediction for one reading.

        Returns a dict with the model probability, the Table 11 band, the
        recommended action, the per-metric labels and any rule-based
        override that was applied.
        """
        z = self.z_score(readings)
        probability = sigmoid(z)

        labels = metric_labels(readings)

        # --- Table 11 band ------------------------------------------------
        if probability >= self.thresholds["high"]:
            risk_level = "high"
        elif probability >= self.thresholds["moderate"]:
            risk_level = "medium"
        else:
            risk_level = "low"

        # --- Rule-based safety overrides ----------------------------------
        critical = critical_flags(readings)
        elevated = elevated_flags(readings)
        if critical:
            risk_level = "high"
        elif risk_level == "low" and elevated:
            risk_level = "medium"

        return {
            "risk_level": risk_level,
            "risk_label": RISK_LABELS[risk_level],
            "probability": round(probability, 4),
            "linear_score": round(z, 4),
            "recommended_action": ACTIONS[risk_level],
            "labels": labels,
            "overrides": {"critical": critical, "elevated": elevated},
            "model": {
                "name": self.spec.get("name", "mommalife_maternal_risk_lr"),
                "version": self.spec.get("version", "unknown"),
                "algorithm": self.spec.get("algorithm", "logistic_regression"),
            },
            "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }


# --- Rule-based helpers (shared with training/reporting scripts) -----------

def critical_flags(r: VitalReadings) -> list:
    """Documented critical thresholds — each one forces a High result."""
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
    """Documented elevated thresholds — floor the result at Moderate."""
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
