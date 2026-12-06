"""Inference service composed from a validator and fitted model."""

import math
from collections.abc import Mapping, Sequence
from numbers import Real

import numpy as np
import pandas as pd

from .validator import DataValidator
from .preprocessing import ApprovalRateAdder


class RecordValidationError(ValueError):
    """Structured validation failure for one inference record."""

    def __init__(self, issues: Sequence[Mapping[str, object]]) -> None:
        self.issues = [dict(issue) for issue in issues]
        super().__init__("Record validation failed.")


class StudentOutcomeService:
    """Validate raw records and return model predictions and probabilities."""

    def __init__(
        self,
        validator: DataValidator,
        model: object,
        *,
        feature_order: Sequence[str],
        threshold: float | None = None,
    ) -> None:
        if not isinstance(validator, DataValidator):
            raise TypeError("validator must be a DataValidator.")
        if isinstance(feature_order, (str, bytes)):
            raise TypeError("feature_order must be a sequence of feature names.")
        normalized_features = tuple(feature_order)
        if not normalized_features:
            raise ValueError("feature_order must not be empty.")
        if any(
            not isinstance(feature, str) or not feature
            for feature in normalized_features
        ):
            raise ValueError("feature_order must contain non-empty strings only.")
        duplicates = sorted(
            {
                feature
                for feature in normalized_features
                if normalized_features.count(feature) > 1
            }
        )
        if duplicates:
            raise ValueError(f"feature_order contains duplicates: {duplicates}")
        if normalized_features != validator.model_features:
            raise ValueError(
                "feature_order must exactly match validator.model_features."
            )
        missing_approval_columns = sorted(
            set(ApprovalRateAdder.required_columns) - set(normalized_features)
        )
        if missing_approval_columns:
            raise ValueError(
                "feature_order is missing approval-rate source columns: "
                f"{missing_approval_columns}"
            )
        if not callable(getattr(model, "predict_proba", None)):
            raise TypeError("model must provide a callable predict_proba() method.")

        model_features = getattr(model, "feature_names_in_", None)
        if model_features is not None and tuple(model_features) != normalized_features:
            raise ValueError(
                "feature_order must exactly match the fitted model feature order."
            )
        classes = getattr(model, "classes_", None)
        if classes is None and hasattr(model, "named_steps"):
            final_model = model.named_steps.get("model")
            classes = getattr(final_model, "classes_", None)
        if classes is None:
            raise ValueError("The model must be fitted and expose classes_.")
        normalized_classes = np.asarray(classes)
        if normalized_classes.ndim != 1 or len(normalized_classes) == 0:
            raise ValueError("Model classes_ must be a non-empty one-dimensional array.")
        if len(set(normalized_classes.tolist())) != len(normalized_classes):
            raise ValueError("Model classes_ must not contain duplicates.")

        if threshold is not None:
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, Real)
                or not math.isfinite(float(threshold))
                or not 0 <= float(threshold) <= 1
            ):
                raise ValueError("threshold must be between 0 and 1 or None.")
            if "Dropout" not in normalized_classes:
                raise ValueError(
                    "Thresholding requires the model to include the Dropout class."
                )

        self._validator = validator
        self._model = model
        self._feature_order = normalized_features
        self._classes = normalized_classes
        self._threshold = None if threshold is None else float(threshold)

    @property
    def validator(self) -> DataValidator:
        return self._validator

    @property
    def feature_order(self) -> tuple[str, ...]:
        return self._feature_order

    @property
    def threshold(self) -> float | None:
        return self._threshold

    def predict(self, record: Mapping[str, object]) -> dict[str, object]:
        """Predict one raw record or return validation issues to the caller."""
        issues = self._validator.validate_record(record)
        if issues:
            raise RecordValidationError(issues)

        frame = pd.DataFrame(
            [[record[column] for column in self._feature_order]],
            columns=self._feature_order,
        )
        try:
            probability_matrix = np.asarray(
                self._model.predict_proba(frame), dtype=float
            )
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "predict_proba() must return numeric probabilities."
            ) from error
        if probability_matrix.shape != (1, len(self._classes)):
            raise RuntimeError(
                "predict_proba() returned an unexpected shape: "
                f"{probability_matrix.shape}"
            )
        probabilities = probability_matrix[0]
        if (
            not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or not np.isclose(probabilities.sum(), 1.0)
        ):
            raise RuntimeError("predict_proba() returned invalid probabilities.")
        prediction = str(self._classes[int(np.argmax(probabilities))])

        if self._threshold is not None:
            dropout_index = int(np.where(self._classes == "Dropout")[0][0])
            if probabilities[dropout_index] >= self._threshold:
                prediction = "Dropout"

        return {
            "predicted_class": prediction,
            "class_probabilities": {
                str(label): float(probability)
                for label, probability in zip(
                    self._classes, probabilities, strict=True
                )
            },
        }
