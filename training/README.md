# Model training

Artifacts for the MommaLife maternal risk model. Everything here reproduces
the model used by the FastAPI service.

## Files

| File | Purpose |
|------|---------|
| `MommaLife_risk_model_training.ipynb` | The study's Colab notebook: cleaning, split, multinomial logistic regression, random-forest baseline, classification report, confusion matrix. |
| `export_model.py` | Non-notebook version of the same pipeline. Writes `../model.json`. |

## Reproduce

```bash
pip install -r training/requirements.txt
python training/export_model.py
```

Expected output:

```
records : 1014 raw -> 451 clean (562 duplicates, 1 implausible)
split   : 360 train / 91 test
accuracy: 0.670 test | 0.661 +/- 0.007 CV
macro-F1: 0.568
```

## Dataset

`../data/maternal_health_risk.csv` is the UCI Maternal Health Risk dataset.

> Ahmed, M. (2020). *Maternal Health Risk* [Dataset]. UCI Machine Learning
> Repository. DOI 10.24432/C5DP5D. CC BY 4.0.

## Rules that matter

- Blood sugar is **mmol/L** in the dataset. The API's rule thresholds are in
  **mg/dL**. Conversion: `1 mmol/L = 18.0182 mg/dL`.
- Duplicates are removed **before** the train/test split. Otherwise identical
  rows appear in both sets and inflate the scores.
- The scaler is fitted on the **training set only**.
- The exported `model.json` includes the scaler mean/scale, one coefficient
  vector per class, the intercepts, and the evaluation metrics.
