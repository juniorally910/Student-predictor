# Student outcome analytics project

This project predicts whether a student will Dropout, remain Enrolled, or Graduate using enrollment-time and first-semester data.

## Structure

```text
analytics_project/
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|   `-- exploratory_analysis.ipynb
|-- src/
|   |-- __init__.py
|   |-- data_loader.py
|   |-- validator.py
|   |-- preprocessing.py
|   |-- models.py
|   |-- evaluation.py
|   `-- pipeline.py
|-- models/
|   `-- final_model.pkl
|-- app/
|   `-- main.py
|-- tests/
|   `-- test_pipeline.py
|-- requirements.txt
`-- run.py
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Train

```powershell
.\.venv\Scripts\python run.py train
```

Use `--quick` for a smaller model search during development.

## Model development workflow

`run.py train` is the single reproducible model-development workflow. It:

1. Loads and standardizes the raw CSV.
2. Creates one stratified train/test split.
3. Fits validation rules on training records and rejects invalid training data.
4. Compares candidate model families with training-only cross-validation.
5. Tunes the Dropout decision threshold using out-of-fold training probabilities.
6. Runs a training-only sensitivity check for the missingness indicator.
7. Fits the locked pipeline, inspects its transformed feature names and verifies
   that the engineered approval-rate feature is present.
8. Evaluates the locked model once on the reserved test set and saves the fitted
   pipeline with its inference metadata.

The command prints the model comparison, the sensitivity table, raw and
transformed feature counts, a sample of transformed names, final test metrics,
and the saved model location.

The Dropout threshold is not a fixed manual constant. Model-family comparison
and threshold selection use nested out-of-fold predictions: hyperparameter
search is repeated inside each outer training fold. The workflow evaluates
candidate thresholds on those predictions, keeps candidates with at least 0.75
Dropout recall, and selects the candidate with the highest macro-F1. The
reserved test set is not used for model, hyperparameter, or threshold selection.

Model files use `joblib`, which relies on Python serialization. Load only model
artifacts produced by this project and obtained from a trusted source; a
malicious serialized file may execute code during loading.

Subgroup metrics are descriptive diagnostics only. They are reported with group
sizes and small-sample warnings because differences from small groups can be
unstable and are not, by themselves, proof of discrimination or fairness.

The EDA notebook also saves `data/processed/cleaned_data.csv` after deterministic
cleaning. This intermediate artifact contains standardized columns and trimmed
text only; learned operations such as imputation, encoding, scaling, and feature
engineering remain inside the fitted model pipeline. `DataLoader` automatically
detects the delimiter when loading either the raw or cleaned CSV.

## Leakage and validation risk register

| Risk | Where it could happen | Prevention | Verification |
|---|---|---|---|
| Scaler, imputer, or encoder learns from all data | Preprocessing before splitting or cross-validation | Keep every learned transformation inside the pipeline | Cross-validation receives raw training features and refits the pipeline on every fold |
| Second-semester fields reveal late information | Feature selection | Exclude every second-semester field from model inputs | Shared schema assertions confirm six exclusions and no overlap with model features |
| Test data influences a decision | EDA, tuning, preprocessing, or feature analysis | Split before EDA and use training rows for every decision | EDA calculations, cross-validation, threshold tuning, and sensitivity tests use training rows only |
| Tuition or debtor status has no verified field-level timestamp | Feature selection | Exclude both fields from model inputs | The shared model schema and API contain neither field |
| Approval-rate division by zero creates a false value | Feature engineering | Return a missing rate when enrolled units are zero and optionally preserve missingness with an indicator | Training compares pipelines with and without the indicator and verifies the engineered feature is present |
| Invalid types, ranges, labels, or category codes reach the model | Batch training or API inference | Validate raw records before prediction | Validation returns structured issues and automated tests cover malformed inputs |

These controls address both statistical and operational leakage. Model quality is
not considered trustworthy unless every input can be reproduced at the stated
prediction time.

## API

```powershell
.\.venv\Scripts\uvicorn app.main:app --reload
```

Open [the student outcome interface](http://127.0.0.1:8000/app) to enter a record or load an example and view the prediction.
The API provides `/health`, `/predict`, and interactive documentation at `/docs`.

## Tests

```powershell
.\.venv\Scripts\pytest
```
