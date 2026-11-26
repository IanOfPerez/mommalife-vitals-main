"""Deprecated: ``model.json`` is now produced by ``training/export_model.py``.

The model is a multinomial logistic regression trained on the UCI Maternal
Health Risk dataset, not a binary fit over the clinic dump. Kept so the old
command still works:

    python prepare_model.py
"""

from __future__ import annotations

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parent / "training" / "export_model.py"),
        run_name="__main__",
    )
