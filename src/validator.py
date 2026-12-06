"""Core-Python record validation."""

from collections.abc import Mapping, Sequence
from numbers import Real

import numpy as np
import pandas as pd

from . import (
    ALLOWED_BINARY_VALUES,
    ALLOWED_TARGETS,
    BINARY_FEATURES,
    MODEL_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    RANGE_RULES,
    TARGET_COLUMN,
)


class DataValidator:
    """Validate raw records using explicit Python collections and loops."""

    def __init__(
        self,
        *,
        model_features: Sequence[str] = MODEL_FEATURES,
        nominal_features: Sequence[str] = NOMINAL_FEATURES,
        binary_features: Sequence[str] = BINARY_FEATURES,
        numeric_features: Sequence[str] = NUMERIC_FEATURES,
        range_rules: Mapping[str, tuple[float, float]] = RANGE_RULES,
        allowed_targets: set[str] = ALLOWED_TARGETS,
    ) -> None:
        self._model_features = tuple(model_features)
        self._nominal_features = tuple(nominal_features)
        self._binary_features = tuple(binary_features)
        self._numeric_features = tuple(numeric_features)
        self._range_rules = dict(range_rules)
        self._allowed_targets = set(allowed_targets)
        self._allowed_category_codes: dict[str, set[Real]] = {}

    @property
    def model_features(self) -> tuple[str, ...]:
        return self._model_features

    @property
    def allowed_category_codes(self) -> dict[str, set[Real]]:
        """Return a defensive copy of learned nominal codes."""
        return {
            column: set(values)
            for column, values in self._allowed_category_codes.items()
        }

    def fit(self, training_frame: pd.DataFrame) -> "DataValidator":
        """Learn allowed nominal codes from training data only."""
        if not isinstance(training_frame, pd.DataFrame):
            raise TypeError("training_frame must be a pandas DataFrame.")
        if training_frame.empty:
            raise ValueError("Cannot fit category rules from an empty DataFrame.")
        duplicate_columns = training_frame.columns[
            training_frame.columns.duplicated()
        ].unique()
        if len(duplicate_columns) > 0:
            raise ValueError(
                "Cannot fit validator with duplicate columns: "
                f"{duplicate_columns.tolist()}"
            )
        missing = set(self._nominal_features) - set(training_frame.columns)
        if missing:
            raise ValueError(f"Cannot fit validator; missing columns: {sorted(missing)}")

        learned_codes: dict[str, set[Real]] = {}
        for column in self._nominal_features:
            values = training_frame[column].tolist()
            missing_count = sum(self._is_missing(value) for value in values)
            if missing_count:
                raise ValueError(
                    f"Cannot fit category rules; {column} contains "
                    f"{missing_count} missing value(s)."
                )
            invalid_values = [
                value for value in values if not self._is_numeric(value)
            ]
            if invalid_values:
                raise ValueError(
                    f"Cannot fit category rules; {column} contains "
                    f"non-numeric values such as {invalid_values[:3]}."
                )
            codes = set(values)
            if not codes:
                raise ValueError(
                    f"Cannot fit category rules; {column} has no valid values."
                )
            learned_codes[column] = codes

        self._allowed_category_codes = learned_codes
        return self

    def set_allowed_category_codes(
        self, category_codes: Mapping[str, Sequence[Real]]
    ) -> "DataValidator":
        """Restore category codes stored in trusted model metadata."""
        if not isinstance(category_codes, Mapping):
            raise TypeError("category_codes must be a mapping.")
        if any(not isinstance(key, str) or not key for key in category_codes):
            raise TypeError("category_codes keys must be non-empty strings.")
        expected = set(self._nominal_features)
        supplied = set(category_codes)
        if supplied != expected:
            raise ValueError(
                "Category-code keys must match nominal features; "
                f"missing={sorted(expected - supplied)}, "
                f"unexpected={sorted(supplied - expected)}."
            )

        restored: dict[str, set[Real]] = {}
        for column in self._nominal_features:
            values = category_codes[column]
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise TypeError(
                    f"Category codes for {column} must be a sequence."
                )
            if len(values) == 0:
                raise ValueError(f"Category codes for {column} must not be empty.")
            invalid = [
                value
                for value in values
                if self._is_missing(value) or not self._is_numeric(value)
            ]
            if invalid:
                raise ValueError(
                    f"Category codes for {column} contain invalid values: "
                    f"{invalid[:3]}"
                )
            unique_values = set(values)
            if len(unique_values) != len(values):
                raise ValueError(
                    f"Category codes for {column} contain duplicates."
                )
            restored[column] = unique_values

        self._allowed_category_codes = restored
        return self

    @staticmethod
    def _is_missing(value: object) -> bool:
        """Return True only when a scalar value represents missing data."""
        try:
            result = pd.isna(value)
        except (TypeError, ValueError):
            return False
        if isinstance(result, (bool, np.bool_)):
            return bool(result)
        return False

    @staticmethod
    def _is_numeric(value: object) -> bool:
        """Handle invalid types without allowing comparisons to crash."""
        if isinstance(value, (bool, np.bool_)):
            return False
        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError):
            return False
        return (
            isinstance(value, (Real, np.integer, np.floating))
            and np.isfinite(numeric_value)
        )

    @staticmethod
    def _issue(
        row: int,
        column: str,
        issue: str,
        value: object = None,
    ) -> dict[str, object]:
        result: dict[str, object] = {
            "row": row,
            "column": column,
            "issue": issue,
        }
        if value is not None:
            result["value"] = value
        return result

    def validate_record(
        self,
        record: Mapping[str, object],
        *,
        row_number: int = 0,
        require_target: bool = False,
    ) -> list[dict[str, object]]:
        """Return all issues for one record instead of raising on bad input."""
        if not isinstance(record, Mapping):
            raise TypeError("record must be a mapping of feature names to values.")
        issues: list[dict[str, object]] = []

        for column in self._model_features:
            if column not in record:
                issues.append(self._issue(row_number, column, "missing column"))
            elif self._is_missing(record[column]):
                issues.append(self._issue(row_number, column, "missing value"))

        for column in self._binary_features:
            value = record.get(column)
            if self._is_missing(value):
                continue
            if not self._is_numeric(value):
                issues.append(
                    self._issue(
                        row_number,
                        column,
                        "wrong type; expected numeric binary value",
                        value,
                    )
                )
            elif value not in ALLOWED_BINARY_VALUES:
                issues.append(
                    self._issue(row_number, column, "invalid binary value", value)
                )

        for column in self._nominal_features:
            value = record.get(column)
            if self._is_missing(value):
                continue
            if not self._is_numeric(value):
                issues.append(
                    self._issue(
                        row_number,
                        column,
                        "wrong type; expected category code",
                        value,
                    )
                )
                continue
            allowed = self._allowed_category_codes.get(column)
            if allowed is not None and value not in allowed:
                issues.append(
                    self._issue(row_number, column, "unknown category code", value)
                )

        for column in self._numeric_features:
            value = record.get(column)
            if self._is_missing(value):
                continue
            if not self._is_numeric(value):
                issues.append(
                    self._issue(
                        row_number,
                        column,
                        "wrong type; expected numeric value",
                        value,
                    )
                )
                continue
            if column in self._range_rules:
                minimum, maximum = self._range_rules[column]
                if not minimum <= float(value) <= maximum:
                    issues.append(
                        self._issue(
                            row_number,
                            column,
                            f"outside allowed range [{minimum}, {maximum}]",
                            value,
                        )
                    )

        target = record.get(TARGET_COLUMN)
        if require_target and self._is_missing(target):
            issues.append(
                self._issue(row_number, TARGET_COLUMN, "missing target value")
            )
        elif not self._is_missing(target):
            if not isinstance(target, str):
                issues.append(
                    self._issue(
                        row_number,
                        TARGET_COLUMN,
                        "wrong type; expected text label",
                        target,
                    )
                )
            elif target not in self._allowed_targets:
                issues.append(
                    self._issue(
                        row_number, TARGET_COLUMN, "invalid target label", target
                    )
                )

        return issues

    def validate_dataframe(
        self, frame: pd.DataFrame, *, require_target: bool = False
    ) -> list[dict[str, object]]:
        """Validate every record and return a list of issue dictionaries."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame.")

        issues: list[dict[str, object]] = []
        if frame.empty:
            issues.append(self._issue(-1, "__dataframe__", "empty dataframe"))

        required_columns = set(self._model_features)
        if require_target:
            required_columns.add(TARGET_COLUMN)
        for column in sorted(required_columns - set(frame.columns)):
            issues.append(self._issue(-1, column, "missing column"))

        duplicate_columns = frame.columns[frame.columns.duplicated()].unique()
        for column in duplicate_columns:
            issues.append(self._issue(-1, str(column), "duplicate column"))

        if issues:
            return issues

        for row_number, record in enumerate(frame.to_dict(orient="records")):
            issues.extend(
                self.validate_record(
                    record,
                    row_number=row_number,
                    require_target=require_target,
                )
            )
        return issues
