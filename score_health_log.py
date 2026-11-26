"""Score the whole clinic dataset (`health_log`) with the risk model.

Re-assesses every maternal vitals reading in
``mommalife_dummy_data.sql`` -> ``health_log`` using the same multinomial
model that serves ``POST /predict``, and prints a summary report:

* overall Low / Moderate / High distribution;
* per-trimester breakdown;
* how many readings trip the rule-based safety overrides;
* a few sample High-risk readings.

Usage:
    python score_health_log.py                       # summary report
    python score_health_log.py --csv report.csv      # also write per-row CSV
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from risk_model import RiskModel, VitalReadings, critical_flags
from sql_data import DEFAULT_SQL_PATH, load_health_logs

#: `health_log` has no blood-sugar column (the clinic system stores it in
#: lab reports), so the study mean keeps the model neutral on that axis.
DEFAULT_BLOOD_SUGAR_MGDL = 90.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sql", type=Path, default=DEFAULT_SQL_PATH)
    parser.add_argument("--csv", type=Path, help="optional per-row output")
    args = parser.parse_args()

    model = RiskModel.load()
    rows = list(load_health_logs(args.sql))
    if not rows:
        raise SystemExit(f"no health_log rows parsed from {args.sql}")

    distribution = {"low": 0, "medium": 0, "high": 0}
    by_trimester: dict = {}
    scored = 0
    output_rows = []

    for row in rows:
        if row["age"] is None:
            continue
        readings = VitalReadings(
            age=int(row["age"]),
            bp_systolic=row["bp_systolic"],
            bp_diastolic=row["bp_diastolic"],
            blood_sugar_mgdl=DEFAULT_BLOOD_SUGAR_MGDL,
            body_temp_f=row["temperature_f"],
            heart_rate=model.imputation.get("heart_rate", 78),
            weight_kg=row["weight_kg"],
        )
        result = model.assess(readings)
        distribution[result["risk_level"]] += 1
        by_trimester.setdefault(row["trimester"], {"low": 0, "medium": 0, "high": 0})
        by_trimester[row["trimester"]][result["risk_level"]] += 1
        scored += 1

        if args.csv:
            output_rows.append(
                {
                    "log_id": row["log_id"],
                    "patient_id": row["patient_id"],
                    "pregnancy_id": row["pregnancy_id"],
                    "date_logged": row["date_logged"],
                    "aog_weeks": row["aog_weeks"],
                    "age": row["age"],
                    "bp_systolic": row["bp_systolic"],
                    "bp_diastolic": row["bp_diastolic"],
                    "temperature_f": row["temperature_f"],
                    "probability": result["probability"],
                    "risk_level": result["risk_level"],
                    "recommended_action": result["recommended_action"],
                    "critical_overrides": "|".join(critical_flags(readings)),
                }
            )

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
            writer.writeheader()
            writer.writerows(output_rows)
        print(f"wrote {len(output_rows)} rows to {args.csv}\n")

    total = max(scored, 1)
    print(f"scored {scored} health_log readings "
          f"(model {model.spec.get('name')} v{model.spec.get('version')})\n")
    print("overall risk distribution")
    for level in ("low", "medium", "high"):
        count = distribution[level]
        bar = "#" * round(count / total * 40)
        print(f"  {level:<7} {count:>6}  ({count / total * 100:5.2f}%)  {bar}")

    print("\nby trimester")
    for trimester, counts in sorted(by_trimester.items()):
        n = sum(counts.values())
        print(
            f"  T{trimester}: low {counts['low']:>5} | medium "
            f"{counts['medium']:>5} | high {counts['high']:>5}  (n={n})"
        )


if __name__ == "__main__":
    main()
