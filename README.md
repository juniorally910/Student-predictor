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

Use Python 3.12. From the project root, create a virtual environment and
install the pinned dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Dataset

Download `data.csv` from the [UCI Predict Students' Dropout and Academic Success dataset](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
and place it at `data/raw/data.csv`. If you download the full archive, extract
it first and copy the CSV without changing its delimiter or headers. The file
is included in this repository. Training and tests use it directly, so running
the exploratory notebook is optional.

Dataset credit: Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L.
(2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning
Repository. [DOI 10.24432/C5MC89](https://doi.org/10.24432/C5MC89), CC BY 4.0.

## Train

```powershell
.\.venv\Scripts\python run.py train
```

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

## Results

### Checked-in model

The bundled histogram gradient boosting model used a Dropout threshold of
`0.3`. Its tuned parameters are `{"l2_regularization": 5.0, "learning_rate": 0.03, "max_iter": 200, "max_leaf_nodes": 15, "min_samples_leaf": 20}`.
Re-evaluating the bundle on the 885-record held-out split gave the following results.

| Held-out metric | Score | Target | Outcome |
|---|---:|---:|---|
| Accuracy | 0.6915254237288135 | | |
| Macro-F1 | 0.6332734260086336 | 0.65 | Did not meet |
| Dropout recall | 0.7323943661971831 | 0.75 | Did not meet |

The confusion matrix was `[[208,45,31],[57,66,36],[35,69,338]]`. Rows are actual
labels and columns are predictions, both in the order Dropout, Enrolled,
Graduate. Enrolled had the lowest class recall (`0.41509433962264153`).

### Reproduced candidate comparison

This local run used a reduced hyperparameter search and the same stratified
80/20 split with seed 42.
The tuned candidates used nested cross-validation. The majority baseline used
ordinary out-of-fold predictions. The model bundle for this run was saved separately
from the checked-in model used in the API demonstration.

| Candidate | Mean CV macro-F1 | Fold SD | Selected parameters |
|---|---:|---:|---|
| Gradient boosting | 0.674421 | 0.011528 | `{"model__l2_regularization": 0.1, "model__learning_rate": 0.1, "model__max_iter": 60, "model__max_leaf_nodes": 15, "model__min_samples_leaf": 10}` |
| Logistic regression | 0.655660 | 0.011752 | `{"model__C": 0.1}` |
| Random forest | 0.652126 | 0.008159 | `{"model__max_depth": 8, "model__max_features": "sqrt", "model__min_samples_leaf": 1, "model__n_estimators": 40}` |
| Dummy majority | 0.222013 | 0.000187 | `{"strategy": "most_frequent"}` |

The selected model was **Gradient boosting**. The Dropout threshold was `0.3`.

- **Macro-F1 target of 0.65:** did not meet on the test set (`0.6358631473944198`).
- **Dropout recall target of 0.75:** met on the test set (`0.7535211267605634`).

The held-out test output below was copied from the run. The confusion matrix
uses the label order Dropout, Enrolled, Graduate for both rows (actual) and
columns (predicted).

```json
{
  "accuracy": 0.6983050847457627,
  "macro_f1": 0.6358631473944198,
  "dropout_recall": 0.7535211267605634,
  "confusion_matrix": [
    [
      214,
      41,
      29
    ],
    [
      56,
      62,
      41
    ],
    [
      28,
      72,
      342
    ]
  ],
  "dropout_precision": 0.7181208053691275,
  "dropout_f1": 0.7353951890034365,
  "enrolled_precision": 0.35428571428571426,
  "enrolled_recall": 0.389937106918239,
  "enrolled_f1": 0.3712574850299401,
  "graduate_precision": 0.8300970873786407,
  "graduate_recall": 0.7737556561085973,
  "graduate_f1": 0.8009367681498829,
  "classification_report": {
    "Dropout": {
      "precision": 0.7181208053691275,
      "recall": 0.7535211267605634,
      "f1-score": 0.7353951890034365,
      "support": 284.0
    },
    "Enrolled": {
      "precision": 0.35428571428571426,
      "recall": 0.389937106918239,
      "f1-score": 0.3712574850299401,
      "support": 159.0
    },
    "Graduate": {
      "precision": 0.8300970873786407,
      "recall": 0.7737556561085973,
      "f1-score": 0.8009367681498829,
      "support": 442.0
    },
    "accuracy": 0.6983050847457627,
    "macro avg": {
      "precision": 0.6341678690111608,
      "recall": 0.6390712965957999,
      "f1-score": 0.6358631473944198,
      "support": 885.0
    },
    "weighted avg": {
      "precision": 0.7086787004718871,
      "recall": 0.6983050847457627,
      "f1-score": 0.7027075992304911,
      "support": 885.0
    }
  },
  "threshold": 0.3
}
```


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

Open [the student outcome interface](http://127.0.0.1:8000/app) to enter a record and view the prediction.
The API provides `/health`, `/predict`, and interactive documentation at `/docs`.

## API demonstration

These requests were sent to `POST /predict` with `Content-Type: application/json`
against the running local FastAPI app with the checked-in model. The three valid
inputs come from the training data, with their target labels omitted from the
requests. The fourth request changes one example's age to 9 to test validation.
Each response body is reproduced as returned by the server.

### Valid request from a Dropout training record

Request

```json
{
  "marital_status": 1,
  "application_mode": 39,
  "course": 9130,
  "previous_qualification": 1,
  "nationality": 1,
  "mothers_qualification": 1,
  "fathers_qualification": 1,
  "mothers_occupation": 90,
  "fathers_occupation": 1,
  "daytime_evening_attendance": 1,
  "displaced": 1,
  "educational_special_needs": 0,
  "gender": 1,
  "scholarship_holder": 0,
  "international": 0,
  "application_order": 1,
  "previous_qualification_grade": 133.1,
  "admission_grade": 120.0,
  "age_at_enrollment": 41,
  "curricular_units_1st_sem_credited": 0,
  "curricular_units_1st_sem_enrolled": 5,
  "curricular_units_1st_sem_evaluations": 5,
  "curricular_units_1st_sem_approved": 0,
  "curricular_units_1st_sem_grade": 0.0,
  "curricular_units_1st_sem_without_evaluations": 1,
  "unemployment_rate": 12.7,
  "inflation_rate": 3.7,
  "gdp": -1.7
}
```

Response (HTTP 200)

```json
{"predicted_class":"Dropout","class_probabilities":{"Dropout":0.9781351894588357,"Enrolled":0.018687806211457894,"Graduate":0.0031770043297063844}}
```

### Valid request from an Enrolled training record

Request

```json
{
  "marital_status": 1,
  "application_mode": 44,
  "course": 9003,
  "previous_qualification": 39,
  "nationality": 1,
  "mothers_qualification": 1,
  "fathers_qualification": 38,
  "mothers_occupation": 9,
  "fathers_occupation": 6,
  "daytime_evening_attendance": 1,
  "displaced": 0,
  "educational_special_needs": 0,
  "gender": 1,
  "scholarship_holder": 0,
  "international": 0,
  "application_order": 1,
  "previous_qualification_grade": 140.0,
  "admission_grade": 140.0,
  "age_at_enrollment": 21,
  "curricular_units_1st_sem_credited": 0,
  "curricular_units_1st_sem_enrolled": 6,
  "curricular_units_1st_sem_evaluations": 13,
  "curricular_units_1st_sem_approved": 4,
  "curricular_units_1st_sem_grade": 11.75,
  "curricular_units_1st_sem_without_evaluations": 0,
  "unemployment_rate": 15.5,
  "inflation_rate": 2.8,
  "gdp": -4.06
}
```

Response (HTTP 200)

```json
{"predicted_class":"Enrolled","class_probabilities":{"Dropout":0.2760491586659878,"Enrolled":0.6615929958025945,"Graduate":0.06235784553141773}}
```

### Valid request from a Graduate training record

Request

```json
{
  "marital_status": 1,
  "application_mode": 43,
  "course": 9238,
  "previous_qualification": 39,
  "nationality": 1,
  "mothers_qualification": 2,
  "fathers_qualification": 1,
  "mothers_occupation": 1,
  "fathers_occupation": 2,
  "daytime_evening_attendance": 1,
  "displaced": 0,
  "educational_special_needs": 0,
  "gender": 1,
  "scholarship_holder": 0,
  "international": 0,
  "application_order": 1,
  "previous_qualification_grade": 120.0,
  "admission_grade": 118.6,
  "age_at_enrollment": 21,
  "curricular_units_1st_sem_credited": 9,
  "curricular_units_1st_sem_enrolled": 11,
  "curricular_units_1st_sem_evaluations": 14,
  "curricular_units_1st_sem_approved": 10,
  "curricular_units_1st_sem_grade": 12.4,
  "curricular_units_1st_sem_without_evaluations": 0,
  "unemployment_rate": 13.9,
  "inflation_rate": -0.3,
  "gdp": 0.79
}
```

Response (HTTP 200)

```json
{"predicted_class":"Graduate","class_probabilities":{"Dropout":0.15328773468799184,"Enrolled":0.24473937112182947,"Graduate":0.6019728941901787}}
```

### Invalid request with age outside the accepted range

Request

```json
{
  "marital_status": 1,
  "application_mode": 39,
  "course": 9130,
  "previous_qualification": 1,
  "nationality": 1,
  "mothers_qualification": 1,
  "fathers_qualification": 1,
  "mothers_occupation": 90,
  "fathers_occupation": 1,
  "daytime_evening_attendance": 1,
  "displaced": 1,
  "educational_special_needs": 0,
  "gender": 1,
  "scholarship_holder": 0,
  "international": 0,
  "application_order": 1,
  "previous_qualification_grade": 133.1,
  "admission_grade": 120.0,
  "age_at_enrollment": 9,
  "curricular_units_1st_sem_credited": 0,
  "curricular_units_1st_sem_enrolled": 5,
  "curricular_units_1st_sem_evaluations": 5,
  "curricular_units_1st_sem_approved": 0,
  "curricular_units_1st_sem_grade": 0.0,
  "curricular_units_1st_sem_without_evaluations": 1,
  "unemployment_rate": 12.7,
  "inflation_rate": 3.7,
  "gdp": -1.7
}
```

Response (HTTP 422)

```json
{"detail":[{"type":"greater_than_equal","loc":["body","age_at_enrollment"],"msg":"Input should be greater than or equal to 15","input":9,"ctx":{"ge":15}}]}
```


## Tests

```powershell
.\.venv\Scripts\pytest
```

## Limitations

- The data come from one higher education institution. A random holdout
  estimates performance on similar records. Validation on later cohorts and
  other institutions is needed before applying the model there.
- Predictions require first-semester results, so the model cannot support
  enrollment-day screening. The associations are predictive and do not
  establish why a student drops out.
- The classes are imbalanced, and a single aggregate score can hide weaker
  performance on a particular outcome or subgroup. Small subgroup samples make
  error rates uncertain. The returned probabilities have not been independently
  validated for calibration on new cohorts.
- Use predictions to support adviser-led outreach. False positives can lead to
  unnecessary outreach, and false negatives can leave students without timely
  support. Avoid using the output as the sole basis for decisions about a student.

## AI Use Statement

I used AI to understand how Docker works and for guidance on using
Docker to build and run the project. I also use AI to help me debug my code 