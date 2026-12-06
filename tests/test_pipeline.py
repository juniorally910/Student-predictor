"""Integration tests for validation, preprocessing, persistence, and the API."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from app import main as app_main
from app.main import app
from src import (
    BINARY_FEATURES,
    MODEL_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)
from src.data_loader import DataLoader
from src.evaluation import ModelTrainerEvaluator
from src.pipeline import RecordValidationError, StudentOutcomeService
from src.preprocessing import ApprovalRateAdder, PreprocessingBuilder
from src.validator import DataValidator
from src.models import load_model, save_model


@pytest.fixture(scope="session")
def split_frames():
    return DataLoader.split(DataLoader(RAW_DATA_PATH).load())


@pytest.fixture(scope="session")
def validator(split_frames):
    train_frame, _ = split_frames
    return DataValidator().fit(train_frame)


@pytest.fixture(scope="session")
def fitted_pipeline(split_frames):
    train_frame, _ = split_frames
    builder = PreprocessingBuilder()
    features = builder.model_features()
    pipeline = builder.build_pipeline(
        LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        )
    )
    pipeline.fit(train_frame.loc[:, features], train_frame[TARGET_COLUMN])
    return pipeline


@pytest.fixture(scope="session")
def prediction_service(validator, fitted_pipeline):
    return StudentOutcomeService(
        validator,
        fitted_pipeline,
        feature_order=validator.model_features,
    )


@pytest.fixture(scope="module")
def lightweight_evaluation(split_frames):
    train_frame, test_frame = split_frames
    development = (
        train_frame.groupby(TARGET_COLUMN, group_keys=False)
        .head(12)
        .sample(frac=1, random_state=42)
    )
    holdout = (
        test_frame.groupby(TARGET_COLUMN, group_keys=False)
        .head(4)
        .sample(frac=1, random_state=42)
    )
    X_train = development.loc[:, MODEL_FEATURES]
    y_train = development[TARGET_COLUMN]
    X_test = holdout.loc[:, MODEL_FEATURES]
    y_test = holdout[TARGET_COLUMN]

    evaluator = ModelTrainerEvaluator(
        PreprocessingBuilder(min_category_frequency=2),
        cv=StratifiedKFold(n_splits=2, shuffle=True, random_state=42),
    )
    comparison = evaluator.compare_models(X_train, y_train, quick=True)
    selected_name, selected_pipeline = evaluator.select_model(comparison)
    selection_procedure = evaluator.selection_estimator(selected_name)
    threshold, threshold_table = evaluator.tune_dropout_threshold(
        selection_procedure,
        X_train,
        y_train,
        minimum_recall=0.0,
    )
    selected_pipeline.fit(X_train, y_train)

    return {
        "evaluator": evaluator,
        "comparison": comparison,
        "selected_name": selected_name,
        "selected_pipeline": selected_pipeline,
        "threshold": threshold,
        "threshold_table": threshold_table,
        "X_test": X_test,
        "y_test": y_test,
    }


def _json_safe_record(record):
    result = {
        key: value.item() if hasattr(value, "item") else value
        for key, value in record.items()
    }
    integer_fields = {
        "application_order",
        "age_at_enrollment",
        "curricular_units_1st_sem_credited",
        "curricular_units_1st_sem_enrolled",
        "curricular_units_1st_sem_evaluations",
        "curricular_units_1st_sem_approved",
        "curricular_units_1st_sem_without_evaluations",
    }
    for field in set(NOMINAL_FEATURES + BINARY_FEATURES) | integer_fields:
        result[field] = int(result[field])
    return result


def test_loader_autodetects_processed_csv(tmp_path):
    processed_path = tmp_path / "cleaned_data.csv"
    pd.DataFrame(
        {
            "Admission Grade": [125.5],
            "Target": [" Graduate "],
        }
    ).to_csv(processed_path, index=False)

    loaded = DataLoader(processed_path).load()

    assert loaded.columns.tolist() == ["admission_grade", "target"]
    assert loaded.loc[0, "target"] == "Graduate"


def test_loader_removes_utf8_bom_from_first_column(tmp_path):
    path = tmp_path / "bom.csv"
    path.write_text(
        "\ufeffMarital status;Target\n1;Graduate\n",
        encoding="utf-8",
    )

    loaded = DataLoader(path).load()

    assert loaded.columns.tolist() == ["marital_status", "target"]


def test_loader_rejects_invalid_delimiters(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("target\nGraduate\n", encoding="utf-8")

    with pytest.raises(ValueError, match="empty string"):
        DataLoader(path, delimiter="")
    with pytest.raises(TypeError, match="string or None"):
        DataLoader(path, delimiter=1)


def test_loader_rejects_directory_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a file"):
        DataLoader(tmp_path).load()


def test_split_rejects_empty_frame():
    with pytest.raises(ValueError, match="empty DataFrame"):
        DataLoader.split(pd.DataFrame())


def test_split_rejects_missing_target_values():
    frame = pd.DataFrame(
        {"feature": [1, 2, 3, 4], "target": ["A", "A", "B", None]}
    )

    with pytest.raises(ValueError, match="contains missing values"):
        DataLoader.split(frame)


@pytest.mark.parametrize("test_size", [0, 1, -0.1, 1.1])
def test_split_rejects_invalid_test_size(test_size):
    frame = pd.DataFrame(
        {"feature": range(6), "target": ["A", "A", "A", "B", "B", "B"]}
    )

    with pytest.raises(ValueError, match="greater than 0 and less than 1"):
        DataLoader.split(frame, test_size=test_size)


def test_split_rejects_class_with_one_observation():
    frame = pd.DataFrame(
        {"feature": range(5), "target": ["A", "A", "A", "A", "B"]}
    )

    with pytest.raises(ValueError, match="at least two observations"):
        DataLoader.split(frame, test_size=0.4)


def test_split_rejects_partition_too_small_for_all_classes():
    frame = pd.DataFrame(
        {
            "feature": range(6),
            "target": ["A", "A", "B", "B", "C", "C"],
        }
    )

    with pytest.raises(ValueError, match="cannot place every target class"):
        DataLoader.split(frame, test_size=0.2)


def test_validator_rejects_bad_binary_and_age(validator, split_frames):
    train_frame, _ = split_frames
    record = train_frame.iloc[0].to_dict()
    record["gender"] = 2
    record["age_at_enrollment"] = 150

    issues = validator.validate_record(record)
    pairs = {(issue["column"], issue["issue"]) for issue in issues}
    assert ("gender", "invalid binary value") in pairs
    assert any(
        column == "age_at_enrollment" and "outside allowed range" in issue
        for column, issue in pairs
    )


def test_validator_handles_wrong_types(validator, split_frames):
    train_frame, _ = split_frames
    record = train_frame.iloc[0].to_dict()
    record["age_at_enrollment"] = "abc"
    record["course"] = 999999
    record["admission_grade"] = None

    issues = validator.validate_record(record)
    by_column = {issue["column"]: issue["issue"] for issue in issues}
    assert "wrong type" in by_column["age_at_enrollment"]
    assert by_column["course"] == "unknown category code"
    assert by_column["admission_grade"] == "missing value"


def test_validator_recognizes_numpy_and_pandas_missing_values(
    validator, split_frames
):
    train_frame, _ = split_frames
    record = train_frame.iloc[0].to_dict()
    record["age_at_enrollment"] = np.nan
    record["admission_grade"] = pd.NA

    issues = validator.validate_record(record)
    by_column = {issue["column"]: issue["issue"] for issue in issues}

    assert by_column["age_at_enrollment"] == "missing value"
    assert by_column["admission_grade"] == "missing value"


def test_validator_rejects_booleans_as_numeric_values(validator, split_frames):
    train_frame, _ = split_frames
    record = train_frame.iloc[0].to_dict()
    record["age_at_enrollment"] = True
    record["gender"] = False

    issues = validator.validate_record(record)
    by_column = {issue["column"]: issue["issue"] for issue in issues}

    assert "wrong type" in by_column["age_at_enrollment"]
    assert "wrong type" in by_column["gender"]


def test_validate_dataframe_reports_empty_input(validator):
    issues = validator.validate_dataframe(pd.DataFrame())

    assert any(issue["issue"] == "empty dataframe" for issue in issues)
    assert any(issue["issue"] == "missing column" for issue in issues)


def test_validate_dataframe_reports_missing_required_columns(
    validator, split_frames
):
    train_frame, _ = split_frames
    incomplete = train_frame.drop(columns=["admission_grade"])

    issues = validator.validate_dataframe(incomplete, require_target=True)

    assert {
        "row": -1,
        "column": "admission_grade",
        "issue": "missing column",
    } in issues


def test_validate_dataframe_reports_duplicate_columns(validator, split_frames):
    train_frame, _ = split_frames
    duplicated = train_frame.copy()
    columns = duplicated.columns.tolist()
    columns[1] = columns[0]
    duplicated.columns = columns

    issues = validator.validate_dataframe(duplicated, require_target=True)

    assert any(issue["issue"] == "duplicate column" for issue in issues)


def test_validator_fit_rejects_missing_nominal_values(split_frames):
    train_frame, _ = split_frames
    invalid = train_frame.copy()
    invalid.loc[invalid.index[0], "course"] = np.nan

    with pytest.raises(ValueError, match="course contains 1 missing value"):
        DataValidator().fit(invalid)


def test_validator_fit_rejects_non_numeric_nominal_values(split_frames):
    train_frame, _ = split_frames
    invalid = train_frame.copy()
    invalid["course"] = invalid["course"].astype(object)
    invalid.loc[invalid.index[0], "course"] = "not-a-code"

    with pytest.raises(ValueError, match="course contains non-numeric values"):
        DataValidator().fit(invalid)


def test_validator_rejects_non_mapping_record():
    with pytest.raises(TypeError, match="record must be a mapping"):
        DataValidator().validate_record([1, 2, 3])


def test_validator_rejects_incomplete_restored_category_codes(
    validator,
):
    category_codes = {
        name: tuple(sorted(values))
        for name, values in validator.allowed_category_codes.items()
    }
    category_codes.pop("course")

    with pytest.raises(ValueError, match="keys must match nominal features"):
        DataValidator().set_allowed_category_codes(category_codes)


def test_approval_rate_is_safe_for_zero_enrollment():
    frame = pd.DataFrame(
        {
            "curricular_units_1st_sem_enrolled": [0, 5],
            "curricular_units_1st_sem_approved": [0, 4],
        }
    )
    transformed = ApprovalRateAdder().fit_transform(frame)
    assert np.isnan(transformed.loc[0, "first_semester_approval_rate"])
    assert transformed.loc[1, "first_semester_approval_rate"] == 0.8


def test_approval_rate_requires_both_source_columns():
    frame = pd.DataFrame({"curricular_units_1st_sem_enrolled": [5]})

    with pytest.raises(ValueError, match="missing required columns"):
        ApprovalRateAdder().fit_transform(frame)


def test_preprocessing_builder_rejects_duplicate_and_overlapping_features():
    with pytest.raises(ValueError, match="duplicate features"):
        PreprocessingBuilder(nominal_features=("course", "course"))

    with pytest.raises(ValueError, match="must not overlap"):
        PreprocessingBuilder(
            nominal_features=("course",),
            binary_features=("course",),
            numeric_features=(),
        )


@pytest.mark.parametrize("frequency", [0, -1, 1.5, True])
def test_preprocessing_builder_rejects_invalid_category_frequency(frequency):
    with pytest.raises(ValueError, match="positive integer"):
        PreprocessingBuilder(min_category_frequency=frequency)


@pytest.mark.parametrize("invalid_value", [2, "yes"])
def test_binary_pipeline_rejects_text_and_non_binary_values(
    split_frames, invalid_value
):
    train_frame, _ = split_frames
    features = train_frame.loc[:, MODEL_FEATURES].iloc[:4].copy()
    features["gender"] = features["gender"].astype(object)
    features.loc[features.index[0], "gender"] = invalid_value

    with pytest.raises(ValueError, match="only numeric 0, 1"):
        PreprocessingBuilder().build_pipeline(
            LogisticRegression(max_iter=100)
        ).fit(features, train_frame[TARGET_COLUMN].iloc[:4])


def test_undefined_approval_rate_reaches_numeric_imputer(split_frames):
    train_frame, _ = split_frames
    features = train_frame.loc[:, MODEL_FEATURES].iloc[:4].copy()
    features.loc[features.index[0], "curricular_units_1st_sem_enrolled"] = 0
    features.loc[features.index[0], "curricular_units_1st_sem_approved"] = 0

    engineered = ApprovalRateAdder().fit_transform(features)
    preprocessor = PreprocessingBuilder().build()
    transformed = preprocessor.fit_transform(engineered)
    names = preprocessor.get_feature_names_out()

    assert np.isfinite(transformed).all()
    assert any("first_semester_approval_rate" in name for name in names)
    assert any(
        "missingindicator_first_semester_approval_rate" in name for name in names
    )


def test_scaler_uses_training_data_only(split_frames):
    train_frame, _ = split_frames
    sample = train_frame.loc[:, MODEL_FEATURES].iloc[:6].copy()
    sample["age_at_enrollment"] = [18, 19, 20, 21, 22, 23]
    future = pd.concat([sample.iloc[[0]].copy()] * 20, ignore_index=True)
    future["age_at_enrollment"] = 90

    preprocessor = PreprocessingBuilder().build()
    preprocessor.fit(ApprovalRateAdder().fit_transform(sample))
    scaler = preprocessor.named_transformers_["numeric"].named_steps["scaler"]
    age_position = NUMERIC_FEATURES.index("age_at_enrollment")
    assert scaler.center_[age_position] == np.median(sample["age_at_enrollment"])
    assert scaler.center_[age_position] != np.median(
        pd.concat([sample, future])["age_at_enrollment"]
    )


def test_persisted_pipeline_is_stable(fitted_pipeline, split_frames, tmp_path):
    _, test_frame = split_frames
    sample = test_frame.loc[:, MODEL_FEATURES].iloc[:10]
    probabilities = fitted_pipeline.predict_proba(sample)
    before = fitted_pipeline.predict(sample)
    path = tmp_path / "pipeline.pkl"
    joblib.dump(fitted_pipeline, path)
    after = joblib.load(path).predict(sample)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.array_equal(before, after)


def test_load_model_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        load_model(tmp_path / "missing.pkl")


def test_save_model_rejects_invalid_feature_order(
    fitted_pipeline, validator, tmp_path
):
    category_codes = {
        name: tuple(sorted(values))
        for name, values in validator.allowed_category_codes.items()
    }

    with pytest.raises(ValueError, match="must not be empty"):
        save_model(
            fitted_pipeline,
            tmp_path / "empty.pkl",
            feature_order=(),
            allowed_category_codes=category_codes,
            threshold=None,
        )
    with pytest.raises(ValueError, match="contains duplicates"):
        save_model(
            fitted_pipeline,
            tmp_path / "duplicate.pkl",
            feature_order=("course", "course"),
            allowed_category_codes=category_codes,
            threshold=None,
        )


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan")])
def test_save_model_rejects_invalid_threshold(
    fitted_pipeline, validator, tmp_path, threshold
):
    category_codes = {
        name: tuple(sorted(values))
        for name, values in validator.allowed_category_codes.items()
    }

    with pytest.raises(ValueError, match="between 0 and 1"):
        save_model(
            fitted_pipeline,
            tmp_path / "invalid-threshold.pkl",
            feature_order=tuple(MODEL_FEATURES),
            allowed_category_codes=category_codes,
            threshold=threshold,
        )


def test_save_model_rejects_incomplete_category_metadata(
    fitted_pipeline, validator, tmp_path
):
    category_codes = {
        name: tuple(sorted(values))
        for name, values in validator.allowed_category_codes.items()
    }
    category_codes.pop("course")

    with pytest.raises(ValueError, match="keys do not match"):
        save_model(
            fitted_pipeline,
            tmp_path / "invalid-metadata.pkl",
            feature_order=tuple(MODEL_FEATURES),
            allowed_category_codes=category_codes,
            threshold=None,
        )


def test_model_bundle_round_trip(fitted_pipeline, validator, tmp_path):
    destination = tmp_path / "model.pkl"
    category_codes = {
        name: tuple(sorted(values))
        for name, values in validator.allowed_category_codes.items()
    }
    save_model(
        fitted_pipeline,
        destination,
        feature_order=tuple(MODEL_FEATURES),
        allowed_category_codes=category_codes,
        threshold=0.4,
    )

    bundle = load_model(destination)

    assert bundle.feature_order == tuple(MODEL_FEATURES)
    assert bundle.threshold == 0.4
    assert set(bundle.allowed_category_codes) == set(NOMINAL_FEATURES)


def test_evaluator_enforces_macro_f1_metric():
    with pytest.raises(ValueError, match="must be 'f1_macro'"):
        ModelTrainerEvaluator(
            PreprocessingBuilder(), primary_metric="accuracy"
        )


def test_threshold_tuning_validates_recall_and_dropout_class():
    evaluator = ModelTrainerEvaluator(PreprocessingBuilder())
    X = pd.DataFrame({"feature": [1, 2, 3]})
    y = pd.Series(["Dropout", "Enrolled", "Graduate"])

    with pytest.raises(ValueError, match="minimum_recall"):
        evaluator.tune_dropout_threshold(
            LogisticRegression(), X, y, minimum_recall=1.1
        )

    with pytest.raises(ValueError, match="requires the Dropout class"):
        evaluator.tune_dropout_threshold(
            LogisticRegression(),
            X.iloc[:2],
            pd.Series(["Enrolled", "Graduate"]),
        )


def test_subgroup_checks_validate_columns_and_flag_small_groups():
    frame = pd.DataFrame(
        {
            "gender": [0, 1, 1],
            "scholarship_holder": [0, 0, 1],
            "international": [0, 0, 1],
        }
    )
    truth = pd.Series(["Dropout", "Enrolled", "Graduate"])
    predictions = np.asarray(["Dropout", "Graduate", "Graduate"])

    result = ModelTrainerEvaluator.subgroup_checks(
        frame,
        truth,
        predictions,
        minimum_group_size=5,
    )

    assert result["small_sample_warning"].all()
    assert (result["n"] > 0).all()

    with pytest.raises(ValueError, match="Subgroup columns are missing"):
        ModelTrainerEvaluator.subgroup_checks(
            frame.drop(columns=["international"]),
            truth,
            predictions,
        )


def test_compare_models_evaluates_all_candidates(lightweight_evaluation):
    comparison = lightweight_evaluation["comparison"]

    assert set(comparison["model"]) == {
        "Dummy majority",
        "Logistic regression",
        "Random forest",
        "Gradient boosting",
    }
    assert comparison["cv_mean_macro_f1"].between(0, 1).all()
    assert comparison["cv_std_macro_f1"].ge(0).all()
    assert set(comparison["evaluation_method"]) == {"oof", "nested_oof"}


def test_select_model_uses_highest_nested_macro_f1(lightweight_evaluation):
    comparison = lightweight_evaluation["comparison"]

    assert lightweight_evaluation["selected_name"] == comparison.iloc[0]["model"]
    assert hasattr(lightweight_evaluation["selected_pipeline"], "fit")


def test_threshold_tuning_returns_eligible_training_threshold(
    lightweight_evaluation,
):
    threshold = lightweight_evaluation["threshold"]
    table = lightweight_evaluation["threshold_table"]

    assert threshold is not None
    assert 0 <= threshold <= 1
    chosen = table.loc[table["threshold"].eq(threshold)].iloc[0]
    assert chosen["dropout_recall"] >= 0.0


def test_final_evaluation_runs_on_holdout(lightweight_evaluation):
    result = lightweight_evaluation["evaluator"].final_evaluation(
        lightweight_evaluation["selected_pipeline"],
        lightweight_evaluation["X_test"],
        lightweight_evaluation["y_test"],
        threshold=lightweight_evaluation["threshold"],
    )

    assert 0 <= result["accuracy"] <= 1
    assert 0 <= result["macro_f1"] <= 1
    assert 0 <= result["dropout_recall"] <= 1
    assert np.asarray(result["confusion_matrix"]).shape == (3, 3)
    assert len(result["predictions"]) == len(lightweight_evaluation["y_test"])


def test_health_and_prediction_endpoints(prediction_service, split_frames):
    _, test_frame = split_frames
    record = _json_safe_record(
        test_frame.loc[:, MODEL_FEATURES].iloc[0].to_dict()
    )
    with TestClient(app) as client:
        app.state.service = prediction_service
        app.state.model_loaded = True
        app.state.load_error = None
        assert client.get("/health").json()["model_loaded"] is True
        response = client.post("/predict", json=record)
        assert response.status_code == 200
        assert response.json()["predicted_class"] in {
            "Dropout", "Enrolled", "Graduate"
        }
        assert abs(sum(response.json()["class_probabilities"].values()) - 1) < 1e-9


def test_successful_startup_loads_saved_model(
    monkeypatch, tmp_path, fitted_pipeline, validator, split_frames
):
    model_path = tmp_path / "startup-model.pkl"
    category_codes = {
        name: tuple(sorted(values))
        for name, values in validator.allowed_category_codes.items()
    }
    save_model(
        fitted_pipeline,
        model_path,
        feature_order=tuple(MODEL_FEATURES),
        allowed_category_codes=category_codes,
        threshold=None,
    )
    monkeypatch.setattr(app_main, "MODEL_PATH", model_path)
    _, test_frame = split_frames
    record = _json_safe_record(
        test_frame.loc[:, MODEL_FEATURES].iloc[0].to_dict()
    )

    with TestClient(app_main.app) as client:
        health = client.get("/health")
        prediction = client.post("/predict", json=record)

    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    assert prediction.status_code == 200


def test_missing_model_startup_and_prediction_unavailable(
    monkeypatch, tmp_path, split_frames
):
    monkeypatch.setattr(app_main, "MODEL_PATH", tmp_path / "missing.pkl")
    _, test_frame = split_frames
    record = _json_safe_record(
        test_frame.loc[:, MODEL_FEATURES].iloc[0].to_dict()
    )

    with TestClient(app_main.app) as client:
        health = client.get("/health")
        prediction = client.post("/predict", json=record)

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["model_loaded"] is False
    assert prediction.status_code == 503
    assert "missing.pkl" not in prediction.text


def test_health_does_not_expose_internal_startup_error():
    with TestClient(app) as client:
        app.state.service = None
        app.state.model_loaded = False
        app.state.load_error = "C:/private/models/final_model.pkl failed"

        response = client.get("/health")
        payload = response.json()

        assert response.status_code == 200
        assert payload["status"] == "degraded"
        assert payload["model_loaded"] is False
        assert "load_error" not in payload
        assert "C:/private" not in payload["message"]


def test_invalid_api_input_fails_cleanly(prediction_service, split_frames):
    _, test_frame = split_frames
    record = _json_safe_record(
        test_frame.loc[:, MODEL_FEATURES].iloc[0].to_dict()
    )
    record["course"] = 999999
    with TestClient(app) as client:
        app.state.service = prediction_service
        app.state.model_loaded = True
        app.state.load_error = None
        response = client.post("/predict", json=record)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["message"] == "Record validation failed."
        assert any(
            issue["column"] == "course"
            and issue["issue"] == "unknown category code"
            for issue in detail["issues"]
        )


def test_prediction_service_raises_structured_validation_error(
    prediction_service, split_frames
):
    _, test_frame = split_frames
    record = test_frame.loc[:, MODEL_FEATURES].iloc[0].to_dict()
    record["age_at_enrollment"] = 5

    with pytest.raises(RecordValidationError) as captured:
        prediction_service.predict(record)

    assert any(
        issue["column"] == "age_at_enrollment"
        for issue in captured.value.issues
    )


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), True])
def test_prediction_service_rejects_invalid_threshold(
    validator, fitted_pipeline, threshold
):
    with pytest.raises(ValueError, match="threshold must be between"):
        StudentOutcomeService(
            validator,
            fitted_pipeline,
            feature_order=validator.model_features,
            threshold=threshold,
        )


def test_prediction_service_rejects_duplicate_feature_order(
    validator, fitted_pipeline
):
    duplicated = validator.model_features + (validator.model_features[0],)

    with pytest.raises(ValueError, match="contains duplicates"):
        StudentOutcomeService(
            validator,
            fitted_pipeline,
            feature_order=duplicated,
        )


def test_prediction_service_requires_probability_support(validator):
    class PredictOnlyModel:
        classes_ = np.asarray(["Dropout", "Enrolled", "Graduate"])

        def predict(self, frame):
            return np.asarray(["Graduate"])

    with pytest.raises(TypeError, match="predict_proba"):
        StudentOutcomeService(
            validator,
            PredictOnlyModel(),
            feature_order=validator.model_features,
        )


def test_prediction_service_requires_dropout_for_thresholding(validator):
    class TwoClassProbabilityModel:
        feature_names_in_ = np.asarray(validator.model_features)
        classes_ = np.asarray(["Enrolled", "Graduate"])

        def predict_proba(self, frame):
            return np.asarray([[0.4, 0.6]])

    with pytest.raises(ValueError, match="include the Dropout class"):
        StudentOutcomeService(
            validator,
            TwoClassProbabilityModel(),
            feature_order=validator.model_features,
            threshold=0.4,
        )


def test_prediction_service_requires_validator_feature_agreement(
    validator, fitted_pipeline
):
    mismatched_order = validator.model_features[:-1]

    with pytest.raises(ValueError, match="validator.model_features"):
        StudentOutcomeService(
            validator,
            fitted_pipeline,
            feature_order=mismatched_order,
        )


def test_prediction_service_requires_approval_rate_sources():
    feature_order = tuple(
        feature
        for feature in MODEL_FEATURES
        if feature != "curricular_units_1st_sem_enrolled"
    )
    validator = DataValidator(model_features=feature_order)

    class ProbabilityModel:
        feature_names_in_ = np.asarray(feature_order)
        classes_ = np.asarray(["Dropout", "Enrolled", "Graduate"])

        def predict_proba(self, frame):
            return np.asarray([[0.2, 0.3, 0.5]])

    with pytest.raises(ValueError, match="approval-rate source columns"):
        StudentOutcomeService(
            validator,
            ProbabilityModel(),
            feature_order=feature_order,
        )
