"""Sanity checks for the MommaLife Vitals prediction service.

Verifies that the Python implementation reproduces the multinomial logistic
regression documented in the study and implemented in the Colab notebook
(``training/MommaLife_risk_model_training.ipynb``):

* softmax normalizes the three class scores into probabilities that sum to one;
* the ten sample records from Table 7 (with mmol/L sugar converted);
* the model outputs and rule-layer levels reported in Table 9;
* the rule-based safety overrides (critical / elevated thresholds);
* imputation of missing readings (legacy logs without age / heart rate);
* the HTTP contract of ``main.py`` (single, batch, Celsius input, errors).

Run with:
    python test_prediction.py          # plain asserts, no pytest needed
    pytest test_prediction.py          # or via pytest, if installed
"""

from __future__ import annotations

from risk_model import (
    ACTIONS,
    RiskModel,
    VitalReadings,
    celsius_to_fahrenheit,
    softmax,
)

model = RiskModel.load()


def reading(age, sys_, dia, bs_mgdl, temp_f, hr=None):
    return VitalReadings(
        age=age,
        bp_systolic=sys_,
        bp_diastolic=dia,
        blood_sugar_mgdl=bs_mgdl,
        body_temp_f=temp_f,
        heart_rate=hr,
    )


MMOL = 18.0182  # mg/dL per mmol/L

#: Table 7 sample records with the outputs reported in Table 9.
#: (age, systolic, diastolic, bs mmol/L, temp F, heart rate,
#:  predicted class, final class, (P(Low), P(Moderate), P(High)))
SAMPLE = [
    (25, 130, 80, 15.0, 98, 86, "high", "high", (0.006, 0.106, 0.889)),
    (35, 140, 90, 13.0, 98, 70, "high", "high", (0.034, 0.233, 0.733)),
    (29, 90, 70, 8.0, 100, 80, "low", "medium", (0.524, 0.266, 0.210)),
    (30, 140, 85, 7.0, 98, 70, "low", "high", (0.450, 0.388, 0.162)),
    (35, 120, 60, 6.1, 98, 76, "low", "low", (0.599, 0.354, 0.046)),
    (23, 140, 80, 7.01, 98, 70, "medium", "high", (0.413, 0.433, 0.153)),
    (23, 130, 70, 7.01, 98, 78, "medium", "medium", (0.414, 0.442, 0.144)),
    (35, 85, 60, 11.0, 102, 86, "high", "high", (0.060, 0.250, 0.690)),
    (32, 120, 90, 6.9, 98, 70, "low", "high", (0.714, 0.191, 0.095)),
    (42, 130, 80, 18.0, 98, 70, "high", "high", (0.003, 0.103, 0.895)),
]


def test_softmax_normalizes():
    """Softmax turns three scores into probabilities that sum to one."""
    probs = softmax([0.0, 0.0, 0.0])
    assert all(abs(p - 1 / 3) < 1e-9 for p in probs)

    probs = softmax([1.0, 2.0, 3.0])
    assert abs(sum(probs) - 1.0) < 1e-9
    assert probs[0] < probs[1] < probs[2]


def test_table9_model_and_rule_outputs():
    """The ten sample records reproduce Table 9 (model + final level)."""
    for row in SAMPLE:
        age, sys_, dia, bs_mmol, temp, hr, predicted, final, expected = row
        result = model.assess(reading(age, sys_, dia, bs_mmol * MMOL, temp, hr))

        assert result["predicted_level"] == predicted, (
            f"{age}/{sys_}/{dia}: predicted {result['predicted_level']} "
            f"(expected {predicted})"
        )
        assert result["risk_level"] == final, (
            f"{age}/{sys_}/{dia}: final {result['risk_level']} "
            f"(expected {final})"
        )
        for key, value in zip(("low", "medium", "high"), expected):
            assert abs(result["probabilities"][key] - value) < 0.001, (
                f"{age}/{sys_}/{dia}: P({key}) = "
                f"{result['probabilities'][key]} (expected {value})"
            )


def test_probabilities_sum_to_one():
    for row in SAMPLE:
        age, sys_, dia, bs_mmol, temp, hr = row[:6]
        result = model.assess(reading(age, sys_, dia, bs_mmol * MMOL, temp, hr))
        total = sum(result["probabilities"].values())
        assert abs(total - 1.0) < 1e-3, f"probabilities sum to {total}"


def test_rule_based_safety_overrides():
    """Critical readings force High; elevated readings floor at Moderate."""
    critical = model.assess(reading(20, 145, 70, 85, 98.0, 70))
    assert critical["risk_level"] == "high"
    assert "systolic_bp" in critical["overrides"]["critical"]

    critical = model.assess(reading(20, 115, 92, 85, 98.0, 70))
    assert critical["risk_level"] == "high"
    assert "diastolic_bp" in critical["overrides"]["critical"]

    febrile = model.assess(reading(20, 115, 72, 85, 101.0, 70))
    assert febrile["risk_level"] == "high"
    assert "temperature" in febrile["overrides"]["critical"]

    hyperglycemic = model.assess(reading(20, 115, 72, 200, 98.0, 70))
    assert hyperglycemic["risk_level"] == "high"
    assert "blood_sugar" in hyperglycemic["overrides"]["critical"]

    elevated = model.assess(reading(25, 132, 86, 100, 98.0, 75))
    assert elevated["risk_level"] == "medium"
    assert elevated["overrides"]["critical"] == []
    assert elevated["overrides"]["elevated"]


def test_legacy_readings_are_imputed():
    """Age 0 / missing heart rate fall back to the training means."""
    result = model.assess(reading(0, 118, 76, 92, 98.4, None))
    assert result["risk_level"] == "low"
    assert result["labels"]["heartRate"] == "Not recorded"


def test_per_metric_labels():
    result = model.assess(reading(30, 145, 92, 190, 100.6, 105))
    assert result["labels"] == {
        "bloodPressure": "High",
        "bloodSugar": "High",
        "temperature": "Febrile",
        "heartRate": "High",
    }


def test_celsius_conversion():
    """37C = 98.6F - identical score whichever unit the caller sends."""
    fahrenheit = model.assess(reading(28, 118, 76, 95, 98.6, 72))
    celsius = model.assess(reading(28, 118, 76, 95, celsius_to_fahrenheit(37.0), 72))
    assert fahrenheit["probabilities"] == celsius["probabilities"]
    assert fahrenheit["risk_level"] == celsius["risk_level"]


def test_http_contract():
    """The FastAPI endpoints return the documented payload shape."""
    from fastapi.testclient import TestClient

    from main import app

    client = TestClient(app)

    # --- meta ---
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["algorithm"] == "multinomial_logistic_regression"
    assert client.get("/").json()["model"].startswith("mommalife")

    spec = client.get("/model").json()
    assert spec["metrics"]["accuracy"] == 0.6703
    assert "rule_overrides" in client.get("/actions").json()

    # --- single prediction (Table 7 row 1) ---
    response = client.post(
        "/predict",
        json={
            "age": 25,
            "bp_systolic": 130,
            "bp_diastolic": 80,
            "blood_sugar_mmol": 15.0,
            "body_temp": 98,
            "temperature_unit": "F",
            "heart_rate": 86,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["predicted_level"] == "high"
    assert body["risk_level"] == "high"
    assert body["risk_label"] == "High"
    assert body["recommended_action"] == ACTIONS["high"]
    assert set(body["probabilities"]) == {"low", "medium", "high"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-3
    assert abs(body["probabilities"]["high"] - 0.889) < 0.001
    assert set(body["labels"]) == {
        "bloodPressure",
        "bloodSugar",
        "temperature",
        "heartRate",
    }

    # --- Celsius input is converted server-side ---
    celsius = client.post(
        "/predict",
        json={
            "age": 28,
            "bp_systolic": 118,
            "bp_diastolic": 76,
            "blood_sugar_mgdl": 95,
            "body_temp": 37.0,
            "temperature_unit": "C",
            "heart_rate": 72,
        },
    )
    assert celsius.status_code == 200
    assert celsius.json()["risk_level"] == "low"

    # --- batch ---
    batch = client.post(
        "/predict/batch",
        json={
            "items": [
                {
                    "age": 28,
                    "bp_systolic": 118,
                    "bp_diastolic": 76,
                    "blood_sugar_mgdl": 95,
                    "body_temp": 98.6,
                    "heart_rate": 72,
                },
                {
                    "age": 40,
                    "bp_systolic": 150,
                    "bp_diastolic": 95,
                    "blood_sugar_mgdl": 300,
                    "body_temp": 101.0,
                    "heart_rate": 88,
                },
            ]
        },
    )
    assert batch.status_code == 200
    assert batch.json()["count"] == 2
    assert [p["risk_level"] for p in batch.json()["predictions"]] == [
        "low",
        "high",
    ]

    # --- validation: out-of-range reading is rejected ---
    bad = client.post(
        "/predict",
        json={
            "age": 28,
            "bp_systolic": 400,  # impossible systolic
            "bp_diastolic": 76,
            "body_temp": 98.6,
        },
    )
    assert bad.status_code == 422

    # --- validation: implausible temperature after conversion ---
    bad_temp = client.post(
        "/predict",
        json={
            "age": 28,
            "bp_systolic": 118,
            "bp_diastolic": 76,
            "body_temp": 300,
            "temperature_unit": "F",
        },
    )
    assert bad_temp.status_code == 422


def main() -> None:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
    print(f"\n{len(tests)} checks passed.")


if __name__ == "__main__":
    main()
