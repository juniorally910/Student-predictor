"""Student outcome prediction package and shared project constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "final_model.pkl"
TARGET_COLUMN = "target"
RANDOM_STATE = 42

SECOND_SEMESTER_COLUMNS = (
    "curricular_units_2nd_sem_credited", "curricular_units_2nd_sem_enrolled",
    "curricular_units_2nd_sem_evaluations", "curricular_units_2nd_sem_approved",
    "curricular_units_2nd_sem_grade", "curricular_units_2nd_sem_without_evaluations",
)
NOMINAL_FEATURES = (
    "marital_status", "application_mode", "course", "previous_qualification",
    "nationality", "mothers_qualification", "fathers_qualification",
    "mothers_occupation", "fathers_occupation",
)
BINARY_FEATURES = (
    "daytime_evening_attendance", "displaced", "educational_special_needs",
    "gender", "scholarship_holder", "international",
)
FINANCIAL_STATUS_FEATURES = ("debtor", "tuition_fees_up_to_date")
NUMERIC_FEATURES = (
    "application_order", "previous_qualification_grade", "admission_grade",
    "age_at_enrollment", "curricular_units_1st_sem_credited",
    "curricular_units_1st_sem_enrolled", "curricular_units_1st_sem_evaluations",
    "curricular_units_1st_sem_approved", "curricular_units_1st_sem_grade",
    "curricular_units_1st_sem_without_evaluations", "unemployment_rate",
    "inflation_rate", "gdp",
)
MODEL_FEATURES = NOMINAL_FEATURES + BINARY_FEATURES + NUMERIC_FEATURES
RANGE_RULES = {
    "application_order": (0, 20), "previous_qualification_grade": (0, 200),
    "admission_grade": (0, 200), "age_at_enrollment": (15, 100),
    "curricular_units_1st_sem_credited": (0, 100),
    "curricular_units_1st_sem_enrolled": (0, 100),
    "curricular_units_1st_sem_evaluations": (0, 100),
    "curricular_units_1st_sem_approved": (0, 100),
    "curricular_units_1st_sem_grade": (0, 20),
    "curricular_units_1st_sem_without_evaluations": (0, 100),
    "unemployment_rate": (0, 100), "inflation_rate": (-20, 100),
    "gdp": (-100, 100),
}
ALLOWED_TARGETS = {"Dropout", "Enrolled", "Graduate"}
ALLOWED_BINARY_VALUES = {0, 1}

assert len(MODEL_FEATURES) == 28
assert set(MODEL_FEATURES).isdisjoint(SECOND_SEMESTER_COLUMNS)

from .data_loader import DataLoader
from .evaluation import ModelTrainerEvaluator
from .models import ModelBundle
from .pipeline import RecordValidationError, StudentOutcomeService
from .preprocessing import ApprovalRateAdder, PreprocessingBuilder
from .validator import DataValidator

__all__ = [
    "ApprovalRateAdder", "DataLoader", "DataValidator", "MODEL_FEATURES",
    "ModelBundle", "ModelTrainerEvaluator", "PreprocessingBuilder",
    "RecordValidationError",
    "StudentOutcomeService", "TARGET_COLUMN",
]
