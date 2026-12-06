"""Feature engineering and preprocessing composition."""

from collections.abc import Sequence
from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from . import (
    BINARY_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
)


class ApprovalRateAdder(BaseEstimator, TransformerMixin):
    """Add a safe first-semester approval rate to raw DataFrames."""

    output_column = "first_semester_approval_rate"
    required_columns = (
        "curricular_units_1st_sem_enrolled",
        "curricular_units_1st_sem_approved",
    )

    @classmethod
    def _validate_input(cls, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ApprovalRateAdder expects a pandas DataFrame.")
        missing = [column for column in cls.required_columns if column not in X]
        if missing:
            raise ValueError(
                "ApprovalRateAdder is missing required columns: "
                f"{missing}"
            )

    def fit(self, X: pd.DataFrame, y: object = None) -> "ApprovalRateAdder":
        self._validate_input(X)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_input(X)

        transformed = X.copy()
        enrolled = transformed["curricular_units_1st_sem_enrolled"]
        approved = transformed["curricular_units_1st_sem_approved"]
        safe_denominator = enrolled.replace(0, np.nan)
        transformed[self.output_column] = approved / safe_denominator
        return transformed


class BinaryValueValidator(BaseEstimator, TransformerMixin):
    """Reject non-numeric or non-binary values before binary imputation."""

    def fit(self, X: object, y: object = None) -> "BinaryValueValidator":
        self._validate_values(X)
        values = np.asarray(X)
        if values.ndim != 2:
            raise ValueError("BinaryValueValidator expects a two-dimensional input.")
        self.n_features_in_ = values.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: object) -> object:
        self._validate_values(X)
        return X

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        """Preserve incoming feature names for downstream inspection."""
        if input_features is None:
            if hasattr(self, "feature_names_in_"):
                return self.feature_names_in_.copy()
            if not hasattr(self, "n_features_in_"):
                raise ValueError("BinaryValueValidator must be fitted first.")
            return np.asarray(
                [f"x{index}" for index in range(self.n_features_in_)],
                dtype=object,
            )
        return np.asarray(input_features, dtype=object)

    @staticmethod
    def _validate_values(X: object) -> None:
        values = np.asarray(X, dtype=object).ravel()
        invalid: list[object] = []
        for value in values:
            missing_result = pd.isna(value)
            if isinstance(missing_result, (bool, np.bool_)) and missing_result:
                continue
            if isinstance(value, (bool, np.bool_)):
                invalid.append(value)
            elif not isinstance(value, (Real, np.integer, np.floating)):
                invalid.append(value)
            elif not np.isfinite(float(value)) or value not in (0, 1):
                invalid.append(value)
            if len(invalid) == 3:
                break
        if invalid:
            raise ValueError(
                "Binary features must contain only numeric 0, 1, or missing "
                f"values; invalid examples: {invalid}"
            )


class PreprocessingBuilder:
    """Build consistent preprocessing for training and inference."""

    def __init__(
        self,
        *,
        nominal_features: Sequence[str] = NOMINAL_FEATURES,
        binary_features: Sequence[str] = BINARY_FEATURES,
        numeric_features: Sequence[str] = NUMERIC_FEATURES,
        add_missing_indicator: bool = True,
        min_category_frequency: int = 10,
    ) -> None:
        self._nominal_features = self._validate_feature_group(
            "nominal_features", nominal_features
        )
        self._binary_features = self._validate_feature_group(
            "binary_features", binary_features
        )
        self._numeric_features = self._validate_feature_group(
            "numeric_features", numeric_features
        )
        groups = {
            "nominal_features": set(self._nominal_features),
            "binary_features": set(self._binary_features),
            "numeric_features": set(self._numeric_features),
        }
        overlaps = {
            f"{left} and {right}": sorted(groups[left] & groups[right])
            for left, right in (
                ("nominal_features", "binary_features"),
                ("nominal_features", "numeric_features"),
                ("binary_features", "numeric_features"),
            )
            if groups[left] & groups[right]
        }
        if overlaps:
            raise ValueError(f"Feature groups must not overlap: {overlaps}")
        if ApprovalRateAdder.output_column in set().union(*groups.values()):
            raise ValueError(
                f"{ApprovalRateAdder.output_column} is generated by the pipeline "
                "and must not appear in a raw feature group."
            )
        if isinstance(add_missing_indicator, bool):
            self._add_missing_indicator = add_missing_indicator
        else:
            raise TypeError("add_missing_indicator must be a Boolean.")
        if (
            isinstance(min_category_frequency, bool)
            or not isinstance(min_category_frequency, Integral)
            or min_category_frequency <= 0
        ):
            raise ValueError("min_category_frequency must be a positive integer.")
        self._min_category_frequency = int(min_category_frequency)

    @staticmethod
    def _validate_feature_group(
        name: str, features: Sequence[str]
    ) -> tuple[str, ...]:
        if isinstance(features, (str, bytes)):
            raise TypeError(f"{name} must be a sequence of feature names.")
        values = tuple(features)
        if any(not isinstance(feature, str) or not feature for feature in values):
            raise ValueError(f"{name} must contain non-empty strings only.")
        duplicates = sorted(
            {feature for feature in values if values.count(feature) > 1}
        )
        if duplicates:
            raise ValueError(f"{name} contains duplicate features: {duplicates}")
        return values

    @property
    def nominal_features(self) -> tuple[str, ...]:
        return self._nominal_features

    @property
    def binary_features(self) -> tuple[str, ...]:
        return self._binary_features

    @property
    def numeric_features(self) -> tuple[str, ...]:
        return self._numeric_features

    @property
    def add_missing_indicator(self) -> bool:
        return self._add_missing_indicator

    def model_features(self) -> tuple[str, ...]:
        return self._nominal_features + self._binary_features + self._numeric_features

    def build(self) -> ColumnTransformer:
        """Create an unfitted ColumnTransformer."""
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "one_hot",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=self._min_category_frequency,
                        sparse_output=False,
                    ),
                ),
            ]
        )
        binary_pipeline = Pipeline(
            [
                ("validator", BinaryValueValidator()),
                ("imputer", SimpleImputer(strategy="most_frequent")),
            ]
        )
        numeric_pipeline = Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        add_indicator=self._add_missing_indicator,
                    ),
                ),
                ("scaler", RobustScaler()),
            ]
        )
        numeric_with_ratio = self._numeric_features + (
            ApprovalRateAdder.output_column,
        )
        return ColumnTransformer(
            [
                ("nominal", categorical_pipeline, self._nominal_features),
                (
                    "binary",
                    binary_pipeline,
                    self._binary_features,
                ),
                ("numeric", numeric_pipeline, numeric_with_ratio),
            ]
        )

    def build_pipeline(self, estimator: BaseEstimator) -> Pipeline:
        """Compose raw feature engineering, preprocessing, and a model."""
        return Pipeline(
            [
                ("approval_rate", ApprovalRateAdder()),
                (
                    "preprocessing",
                    self.build(),
                ),
                ("model", estimator),
            ]
        )
