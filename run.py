"""Single reproducible entry point for training and inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import MODEL_PATH, RAW_DATA_PATH, TARGET_COLUMN
from src.data_loader import DataLoader
from src.evaluation import ModelTrainerEvaluator
from src.models import load_model, save_model
from src.pipeline import StudentOutcomeService
from src.preprocessing import PreprocessingBuilder
from src.validator import DataValidator


def _json_default(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object is not JSON serializable: {type(value).__name__}")


def train(*, quick: bool = False) -> None:
    """Load, split, tune, evaluate once, and save one self-contained model."""
    frame = DataLoader(RAW_DATA_PATH).load()
    train_frame, test_frame = DataLoader.split(frame)

    validator = DataValidator().fit(train_frame)
    issues = validator.validate_dataframe(train_frame, require_target=True)
    if issues:
        raise ValueError(
            f"Training data failed validation with {len(issues)} issues: {issues[:10]}"
        )

    builder = PreprocessingBuilder(add_missing_indicator=True)
    feature_order = builder.model_features()
    X_train = train_frame.loc[:, feature_order]
    y_train = train_frame[TARGET_COLUMN]
    X_test = test_frame.loc[:, feature_order]
    y_test = test_frame[TARGET_COLUMN]

    evaluator = ModelTrainerEvaluator(builder)
    comparison = evaluator.compare_models(X_train, y_train, quick=quick)
    selected_name, selected_pipeline = evaluator.select_model(comparison)
    selection_procedure = evaluator.selection_estimator(selected_name)
    threshold, _ = evaluator.tune_dropout_threshold(
        selection_procedure, X_train, y_train, minimum_recall=0.75
    )
    indicator_sensitivity = evaluator.missing_indicator_sensitivity(
        selected_pipeline, X_train, y_train
    )

    selected_pipeline.fit(X_train, y_train)
    transformed_feature_names = selected_pipeline.named_steps[
        "preprocessing"
    ].get_feature_names_out()
    transformed_feature_summary = {
        "raw_feature_count": int(X_train.shape[1]),
        "transformed_feature_count": len(transformed_feature_names),
        "approval_rate_present": any(
            "approval_rate" in name for name in transformed_feature_names
        ),
        "sample_feature_names": transformed_feature_names[:25].tolist(),
    }
    test_result = evaluator.final_evaluation(
        selected_pipeline, X_test, y_test, threshold=threshold
    )
    test_result.pop("predictions", None)

    save_model(
        selected_pipeline,
        MODEL_PATH,
        feature_order=tuple(feature_order),
        allowed_category_codes={
            name: tuple(sorted(values))
            for name, values in validator.allowed_category_codes.items()
        },
        threshold=threshold,
    )

    print(comparison.to_string(index=False))
    print("\nMissing-indicator sensitivity:")
    print(indicator_sensitivity.to_string(index=False))
    print("\nTransformed feature inspection:")
    print(json.dumps(transformed_feature_summary, indent=2))
    print(f"\nLocked model: {selected_name}")
    print(f"Dropout threshold: {threshold}")
    print(json.dumps(test_result, indent=2, default=_json_default))
    print(f"\nSaved model bundle: {MODEL_PATH}")


def infer(record_path: Path) -> None:
    """Load the trusted local model and predict one JSON record."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Train the model first: python run.py train")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    bundle = load_model(MODEL_PATH)
    validator = DataValidator().set_allowed_category_codes(
        bundle.allowed_category_codes
    )
    service = StudentOutcomeService(
        validator,
        bundle.pipeline,
        feature_order=bundle.feature_order,
        threshold=bundle.threshold,
    )
    print(json.dumps(service.predict(record), indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or run inference for the student outcome model."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train and save the model.")
    train_parser.add_argument("--quick", action="store_true")
    infer_parser = commands.add_parser("infer", help="Predict one JSON record.")
    infer_parser.add_argument("record", type=Path)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    if arguments.command == "train":
        train(quick=arguments.quick)
    else:
        infer(arguments.record)
