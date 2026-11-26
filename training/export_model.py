"""Reproduce the MommaLife multinomial risk model and write ``model.json``.

This is the same pipeline used in the study's Colab notebook
(``training/MommaLife_risk_model_training.ipynb``):

1. load the UCI Maternal Health Risk dataset (``data/maternal_health_risk.csv``),
2. strip whitespace from the column names,
3. drop exact duplicate rows (prevents train/test leakage),
4. remove physiologically implausible heart rates (below 40 bpm),
5. encode the three risk labels,
6. stratified 80:20 train/test split (``random_state=42``),
7. fit a ``StandardScaler`` on the training set only,
8. fit a multinomial logistic regression.

The exported artifact contains the scaler parameters, one coefficient vector
and intercept per class, the evaluation metrics, and the rule thresholds.
``risk_model.py`` reads this file at startup.

Usage:
    python training/export_model.py
    python training/export_model.py --csv data/maternal_health_risk.csv --out model.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

#: CSV column -> JSON feature name. Blood sugar stays in mmol/L, which is the
#: unit the scaler and coefficients were fitted on.
FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
FEATURE_KEYS = [
    "age",
    "bp_systolic",
    "bp_diastolic",
    "blood_sugar_mmol",
    "body_temp_f",
    "heart_rate",
]
CLASS_ORDER = ["low", "medium", "high"]
CLASS_LABELS = {"low": "Low", "medium": "Moderate", "high": "High"}
LABEL_MAP = {"low risk": 0, "mid risk": 1, "high risk": 2}

SEED = 42
TEST_SIZE = 0.20

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "data" / "maternal_health_risk.csv"
DEFAULT_OUT = ROOT / "model.json"

RULE_OVERRIDES = {
    "critical": {
        "bp_systolic": ">= 140",
        "bp_diastolic": ">= 90",
        "body_temp_f": ">= 100.4",
        "blood_sugar_mgdl": ">= 180",
    },
    "elevated_floor": {
        "bp_systolic": ">= 130",
        "bp_diastolic": ">= 85",
        "blood_sugar_mgdl": ">= 126",
        "body_temp_f": ">= 99.5",
    },
}


def build(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    raw_records = len(df)
    duplicates = int(df.duplicated().sum())

    df = df.drop_duplicates().reset_index(drop=True)
    after_duplicates = len(df)

    implausible = int((df["HeartRate"] < 40).sum())
    df = df[df["HeartRate"] >= 40].reset_index(drop=True)

    df["target"] = df["RiskLevel"].str.strip().str.lower().map(LABEL_MAP)
    if df["target"].isna().any():
        bad = df.loc[df["target"].isna(), "RiskLevel"].unique()
        raise SystemExit(f"unexpected risk labels: {bad}")

    X = df[FEATURES]
    y = df["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=1000, random_state=SEED),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    clf = pipeline.named_steps["clf"]
    scaler = pipeline.named_steps["scaler"]

    if not hasattr(clf, "coef_") or clf.coef_.shape[0] != len(CLASS_ORDER):
        raise SystemExit(
            "expected a three-class multinomial fit, got "
            f"{getattr(clf.coef_, 'shape', None)}"
        )

    predictions = pipeline.predict(X_test)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=[CLASS_LABELS[c] for c in CLASS_ORDER],
        output_dict=True,
        zero_division=0,
    )

    spec = {
        "name": "mommalife_maternal_risk_mlr",
        "version": "2.0.0",
        "algorithm": "multinomial_logistic_regression",
        "description": (
            "P(Y=k|x) = softmax(z_k), where z_k = b_k + sum_j c_kj * "
            "(x_j - mean_j) / scale_j over the six standardized indicators. "
            "The predicted class is the highest probability; a rule-based layer "
            "then escalates critical readings."
        ),
        "trained_on": (
            "Maternal Health Risk dataset, UCI Machine Learning Repository "
            "(id 863; also distributed through Kaggle)."
        ),
        "features": FEATURE_KEYS,
        "classes": CLASS_ORDER,
        "class_labels": CLASS_LABELS,
        "scaler": {
            "mean": [float(v) for v in scaler.mean_],
            "scale": [float(v) for v in scaler.scale_],
        },
        "coefficients": {
            cls: [float(v) for v in clf.coef_[i]]
            for i, cls in enumerate(CLASS_ORDER)
        },
        "intercepts": {
            cls: float(clf.intercept_[i]) for i, cls in enumerate(CLASS_ORDER)
        },
        "imputation": {
            "age": int(round(float(X_train["Age"].mean()))),
            "heart_rate": int(round(float(X_train["HeartRate"].mean()))),
            "blood_sugar_mgdl": round(
                float(X_train["BS"].mean()) * 18.0182, 1
            ),
        },
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "macro_precision": round(
                float(precision_score(y_test, predictions, average="macro", zero_division=0)), 4
            ),
            "macro_recall": round(
                float(recall_score(y_test, predictions, average="macro", zero_division=0)), 4
            ),
            "macro_f1": round(
                float(f1_score(y_test, predictions, average="macro", zero_division=0)), 4
            ),
            "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv_accuracy_std": round(float(cv_scores.std()), 4),
            "per_class": {
                name: {
                    "precision": round(float(report[name]["precision"]), 4),
                    "recall": round(float(report[name]["recall"]), 4),
                    "f1": round(float(report[name]["f1-score"]), 4),
                    "support": int(report[name]["support"]),
                }
                for name in [CLASS_LABELS[c] for c in CLASS_ORDER]
            },
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=[0, 1, 2]
            ).tolist(),
            "confusion_matrix_labels": [CLASS_LABELS[c] for c in CLASS_ORDER],
        },
        "training": {
            "source": csv_path.name,
            "raw_records": raw_records,
            "duplicates_removed": duplicates,
            "after_duplicates": after_duplicates,
            "implausible_heart_rate_removed": implausible,
            "clean_records": len(df),
            "train_records": len(X_train),
            "test_records": len(X_test),
            "test_size": TEST_SIZE,
            "random_state": SEED,
            "class_counts": {
                cls: int((y == i).sum()) for i, cls in enumerate(CLASS_ORDER)
            },
        },
        "rule_overrides": RULE_OVERRIDES,
        "units": {
            "blood_sugar_model": "mmol/L",
            "blood_sugar_rules": "mg/dL",
            "blood_sugar_conversion": "1 mmol/L = 18.0182 mg/dL",
            "temperature": "Fahrenheit",
            "blood_pressure": "mmHg",
            "heart_rate": "bpm",
            "age": "years",
        },
    }
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    spec = build(args.csv)
    args.out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    m = spec["metrics"]
    t = spec["training"]
    print(f"wrote {args.out}")
    print(
        f"  records : {t['raw_records']} raw -> {t['clean_records']} clean "
        f"({t['duplicates_removed']} duplicates, "
        f"{t['implausible_heart_rate_removed']} implausible)"
    )
    print(f"  split   : {t['train_records']} train / {t['test_records']} test")
    print(
        f"  accuracy: {m['accuracy']:.3f} test | "
        f"{m['cv_accuracy_mean']:.3f} +/- {m['cv_accuracy_std']:.3f} CV"
    )
    print(f"  macro-F1: {m['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
