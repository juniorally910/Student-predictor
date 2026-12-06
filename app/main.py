"""FastAPI application for one-record student outcome predictions."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from src import MODEL_FEATURES, MODEL_PATH
from src.models import load_model
from src.pipeline import RecordValidationError, StudentOutcomeService
from src.validator import DataValidator

logger = logging.getLogger(__name__)
PUBLIC_LOAD_ERROR = "Model initialization failed. Contact the service administrator."
APP_DIR = Path(__file__).resolve().parent


class StudentRecord(BaseModel):
    """The 28 verified model inputs available by the end of semester one."""

    model_config = ConfigDict(extra="forbid", strict=True)

    marital_status: int
    application_mode: int
    course: int
    previous_qualification: int
    nationality: int
    mothers_qualification: int
    fathers_qualification: int
    mothers_occupation: int
    fathers_occupation: int

    daytime_evening_attendance: Literal[0, 1]
    displaced: Literal[0, 1]
    educational_special_needs: Literal[0, 1]
    gender: Literal[0, 1]
    scholarship_holder: Literal[0, 1]
    international: Literal[0, 1]

    application_order: int = Field(ge=0, le=20)
    previous_qualification_grade: float = Field(ge=0, le=200)
    admission_grade: float = Field(ge=0, le=200)
    age_at_enrollment: int = Field(ge=15, le=100)
    curricular_units_1st_sem_credited: int = Field(ge=0, le=100)
    curricular_units_1st_sem_enrolled: int = Field(ge=0, le=100)
    curricular_units_1st_sem_evaluations: int = Field(ge=0, le=100)
    curricular_units_1st_sem_approved: int = Field(ge=0, le=100)
    curricular_units_1st_sem_grade: float = Field(ge=0, le=20)
    curricular_units_1st_sem_without_evaluations: int = Field(ge=0, le=100)
    unemployment_rate: float = Field(ge=0, le=100)
    inflation_rate: float = Field(ge=-20, le=100)
    gdp: float = Field(ge=-100, le=100)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trusted local model exactly once at application startup."""
    app.state.service = None
    app.state.model_loaded = False
    app.state.load_error = None
    app.state.category_codes = {}

    try:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                "Model artifact is missing. Run: python run.py train"
            )
        bundle = load_model(MODEL_PATH)
        if tuple(bundle.feature_order) != tuple(MODEL_FEATURES):
            raise ValueError(
                "Model artifact uses an outdated feature schema. "
                "Run: python run.py train"
            )
        validator = DataValidator().set_allowed_category_codes(
            bundle.allowed_category_codes
        )
        app.state.service = StudentOutcomeService(
            validator,
            bundle.pipeline,
            feature_order=bundle.feature_order,
            threshold=bundle.threshold,
        )
        app.state.category_codes = {
            name: sorted(int(code) for code in codes)
            for name, codes in bundle.allowed_category_codes.items()
        }
        app.state.model_loaded = True
    except Exception as error:  # retain details internally; expose a generic status
        app.state.load_error = str(error)
        logger.exception("Model initialization failed")

    yield


app = FastAPI(
    title="Student Outcome Prediction API",
    version="1.0.0",
    description=(
        "Predicts Dropout, Enrolled, or Graduate from enrollment-time and "
        "first-semester data."
    ),
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")


@app.get("/app", response_class=FileResponse, include_in_schema=False)
def interface() -> FileResponse:
    return FileResponse(APP_DIR / "templates" / "index.html", media_type="text/html")


@app.get("/app/config", include_in_schema=False)
def interface_config(request: Request) -> dict[str, object]:
    if not request.app.state.model_loaded:
        raise HTTPException(status_code=503, detail=PUBLIC_LOAD_ERROR)

    return {
        "fields": StudentRecord.model_json_schema()["properties"],
        "category_codes": request.app.state.category_codes,
    }


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": "Student Outcome Prediction API",
        "prediction_point": "end of first semester",
        "documentation": "/docs",
    }


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    model_loaded = request.app.state.model_loaded
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "message": None if model_loaded else PUBLIC_LOAD_ERROR,
    }


@app.post("/predict")
def predict(record: StudentRecord, request: Request) -> dict[str, object]:
    if not request.app.state.model_loaded:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "Model is not loaded.",
                "reason": PUBLIC_LOAD_ERROR,
            },
        )

    try:
        return request.app.state.service.predict(record.model_dump())
    except RecordValidationError as error:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Record validation failed.",
                "issues": error.issues,
            },
        ) from error
