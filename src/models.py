"""Persistence helpers for the fitted model pipeline."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import joblib

from . import NOMINAL_FEATURES


@dataclass
class ModelBundle:
    """Runtime view of a fitted pipeline and its inference contract."""

    pipeline: Any
    feature_order: tuple[str, ...]
    allowed_category_codes: dict[str, tuple[float, ...]]
    threshold: float | None


def _validate_feature_order(feature_order: Sequence[str]) -> tuple[str, ...]:
    if isinstance(feature_order, (str, bytes)):
        raise TypeError("feature_order must be a sequence of feature names.")
    normalized = tuple(feature_order)
    if not normalized:
        raise ValueError("feature_order must not be empty.")
    if any(not isinstance(name, str) or not name for name in normalized):
        raise ValueError("feature_order must contain non-empty strings only.")
    duplicates = sorted(
        {name for name in normalized if normalized.count(name) > 1}
    )
    if duplicates:
        raise ValueError(f"feature_order contains duplicates: {duplicates}")
    return normalized


def _validate_category_codes(
    category_codes: Mapping[str, Sequence[Real]],
) -> dict[str, tuple[float, ...]]:
    if not isinstance(category_codes, Mapping):
        raise TypeError("allowed_category_codes must be a mapping.")
    if any(not isinstance(key, str) or not key for key in category_codes):
        raise TypeError(
            "allowed_category_codes keys must be non-empty strings."
        )
    expected = set(NOMINAL_FEATURES)
    supplied = set(category_codes)
    if supplied != expected:
        missing = sorted(expected - supplied)
        unexpected = sorted(supplied - expected)
        raise ValueError(
            "allowed_category_codes keys do not match nominal features; "
            f"missing={missing}, unexpected={unexpected}."
        )

    normalized: dict[str, tuple[float, ...]] = {}
    for column in NOMINAL_FEATURES:
        values = category_codes[column]
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise TypeError(
                f"Category codes for {column} must be a sequence of numbers."
            )
        numeric_values: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"Category codes for {column} must contain numbers only."
                )
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(
                    f"Category codes for {column} must be finite numbers."
                )
            numeric_values.append(numeric_value)
        if not numeric_values:
            raise ValueError(f"Category codes for {column} must not be empty.")
        if len(numeric_values) != len(set(numeric_values)):
            raise ValueError(f"Category codes for {column} contain duplicates.")
        normalized[column] = tuple(numeric_values)
    return normalized


def _validate_threshold(threshold: float | None) -> float | None:
    if threshold is None:
        return None
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise TypeError("threshold must be a number between 0 and 1 or None.")
    normalized = float(threshold)
    if not math.isfinite(normalized) or not 0 <= normalized <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    return normalized


def save_model(
    pipeline: Any,
    path: str | Path,
    *,
    feature_order: tuple[str, ...],
    allowed_category_codes: dict[str, tuple[float, ...]],
    threshold: float | None,
) -> Path:
    """Attach the inference contract and persist one fitted pipeline."""
    normalized_features = _validate_feature_order(feature_order)
    normalized_codes = _validate_category_codes(allowed_category_codes)
    normalized_threshold = _validate_threshold(threshold)

    pipeline.feature_order_ = normalized_features
    pipeline.allowed_category_codes_ = normalized_codes
    pipeline.outcome_threshold_ = normalized_threshold
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, destination)
    return destination


def load_model(path: str | Path) -> ModelBundle:
    """Load a trusted project model.

    joblib uses Python serialization and can execute code while loading. Call
    this function only for model files created by this project and obtained
    from a trusted source.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Model file not found: {source}")

    pipeline = joblib.load(source)
    required_metadata = (
        "feature_order_",
        "allowed_category_codes_",
        "outcome_threshold_",
    )
    missing_metadata = [
        name for name in required_metadata if not hasattr(pipeline, name)
    ]
    if missing_metadata:
        raise ValueError(
            f"Model file is missing required metadata: {missing_metadata}"
        )

    return ModelBundle(
        pipeline=pipeline,
        feature_order=_validate_feature_order(pipeline.feature_order_),
        allowed_category_codes=_validate_category_codes(
            pipeline.allowed_category_codes_
        ),
        threshold=_validate_threshold(pipeline.outcome_threshold_),
    )
