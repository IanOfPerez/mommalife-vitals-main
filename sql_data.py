"""Lightweight parser for ``mommalife_dummy_data.sql``.

The dummy dump is plain MySQL ``INSERT INTO ... VALUES`` statements with
one row per line, so we can read it without a database server.  This
module extracts the tables the prediction service cares about:

* ``health_log``        - the clinic vitals dataset (the model's data source);
* ``patient_user``      - birth dates (to derive maternal age at log time);
* ``pregnancy_record``  - per-pregnancy obstetric risk labels;
* ``risk_assessment``   - stored per-log predictions.

Only the standard library is used, and parsing failures degrade gracefully
(``None`` is returned / empty lists are yielded) so the API can still run
when the dump is not shipped to Render.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from typing import Dict, Iterator, List, Optional

DEFAULT_SQL_PATH = Path(__file__).with_name("mommalife_dummy_data.sql")

#: Columns of interest per table, in dump order.
TABLE_COLUMNS: Dict[str, List[str]] = {
    "health_log": [
        "log_id", "patient_id", "pregnancy_id", "date_logged", "time_logged",
        "aog_weeks", "trimester", "weight", "blood_pressure",
        "respiratory_rate", "temperature", "fundic_height",
        "fetal_heart_tone", "location", "iron_with_folate",
    ],
    "patient_user": [
        "patient_id", "firstname", "lastname", "birth_date", "address",
        "phone_number", "email", "password", "midwife_id",
    ],
    "pregnancy_record": [
        "pregnancy_id", "patient_id", "blood_type", "last_mens_period",
        "obstetric_risk_level", "estimated_due_date", "current_status",
        "created_at", "updated_at",
    ],
    "risk_assessment": [
        "risk_id", "log_id", "risk_level", "prediction_date", "notes",
    ],
}


def load_rows(sql_path: Path = DEFAULT_SQL_PATH, table: str = "health_log") -> List[List[str]]:
    """Return the raw row values of ``table`` as lists of strings."""
    sql_path = Path(sql_path)
    if not sql_path.exists():
        return []

    columns = TABLE_COLUMNS.get(table)
    if columns is None:
        raise ValueError(f"unsupported table: {table}")

    rows: List[List[str]] = []
    capture = False
    with sql_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not capture:
                if line.startswith(f"INSERT INTO {table} "):
                    capture = True
                continue

            stripped = line.strip()
            if stripped.startswith("INSERT INTO"):
                # Another statement started - our block ended.
                capture = False
                continue
            if not stripped.startswith("("):
                continue

            # Trim the trailing "," / ");" before parsing the tuple.
            if stripped.endswith(","):
                stripped = stripped[:-1]
            if stripped.endswith(";"):
                stripped = stripped[:-1]

            values = next(
                csv.reader([stripped], delimiter=",", quotechar="'", skipinitialspace=True)
            )
            if len(values) != len(columns):
                continue  # malformed row - skip rather than mis-align columns
            # The surrounding parentheses land on the first/last values.
            values[0] = values[0].lstrip("(")
            values[-1] = values[-1].rstrip(")")
            rows.append(values)
    return rows


def load_health_logs(sql_path: Path = DEFAULT_SQL_PATH) -> Iterator[dict]:
    """Yield ``health_log`` rows as dicts with parsed, typed values.

    ``blood_pressure`` is split into ``bp_systolic`` / ``bp_diastolic`` and
    ``temperature`` (deg C, as stored by the clinic system) is converted to
    Fahrenheit under ``temperature_f`` - the scale the model uses.
    """
    births = {
        row[0]: row[3]  # patient_id -> birth_date
        for row in load_rows(sql_path, "patient_user")
    }
    pregnancy_risk = {
        row[0]: row[4]  # pregnancy_id -> obstetric_risk_level
        for row in load_rows(sql_path, "pregnancy_record")
    }

    for row in load_rows(sql_path, "health_log"):
        (
            log_id, patient_id, pregnancy_id, date_logged, _time_logged,
            aog_weeks, trimester, weight, blood_pressure, respiratory_rate,
            temperature, fundic_height, fetal_heart_tone, location,
            iron_with_folate,
        ) = row

        try:
            systolic, diastolic = blood_pressure.split("/")
            bp_systolic, bp_diastolic = int(systolic), int(diastolic)
        except ValueError:
            continue

        try:
            temp_c = float(temperature)
        except ValueError:
            continue

        birth_date = births.get(patient_id)
        age_years: Optional[float] = None
        if birth_date:
            try:
                y, m, d = (int(part) for part in birth_date.split("-"))
                ly, lm, ld = (int(part) for part in date_logged.split("-"))
                age_years = round((date(ly, lm, ld) - date(y, m, d)).days / 365.25, 2)
            except ValueError:
                age_years = None

        yield {
            "log_id": int(log_id),
            "patient_id": int(patient_id),
            "pregnancy_id": int(pregnancy_id),
            "date_logged": date_logged,
            "age": age_years,
            "bp_systolic": bp_systolic,
            "bp_diastolic": bp_diastolic,
            "blood_pressure": blood_pressure,
            "temperature_c": temp_c,
            "temperature_f": round(temp_c * 9.0 / 5.0 + 32.0, 2),
            "respiratory_rate": int(respiratory_rate),
            "weight_kg": float(weight),
            "aog_weeks": int(aog_weeks),
            "trimester": int(trimester),
            "fundic_height": float(fundic_height),
            "fetal_heart_tone": int(fetal_heart_tone),
            "location": location,
            "iron_with_folate": iron_with_folate == "1",
            # Pregnancy-level obstetric risk label (Low / Moderate / High).
            "obstetric_risk_level": pregnancy_risk.get(pregnancy_id),
        }
