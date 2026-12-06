"""Model search, nested evaluation, thresholding, and subgroup checks."""

from __future__ import annotations

import json
from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)

from . import RANDOM_STATE
from .preprocessing import PreprocessingBuilder

TARGET_LABELS = ("Dropout", "Enrolled", "Graduate")
SUBGROUP_COLUMNS = ("gender", "scholarship_holder", "international")


class ModelTrainerEvaluator:
    """Compose preprocessing with model search and controlled evaluation."""

    def __init__(
        self,
        preprocessor: PreprocessingBuilder,
        *,
        cv: StratifiedKFold | None = None,
        primary_metric: str = "f1_macro",
        random_state: int = RANDOM_STATE,
    ) -> None:
        if not isinstance(preprocessor, PreprocessingBuilder):
            raise TypeError("preprocessor must be a PreprocessingBuilder.")
        if primary_metric != "f1_macro":
            raise ValueError(
                "primary_metric must be 'f1_macro' because comparison columns "
                "and selection rules are defined as macro-F1."
            )
        self._preprocessor = preprocessor
        self._cv = cv or StratifiedKFold(
            n_splits=5, shuffle=True, random_state=random_state
        )
        self._primary_metric = primary_metric
        self._random_state = random_state
        self._candidate_estimators: dict[str, BaseEstimator] = {}
        self._selection_estimators: dict[str, BaseEstimator] = {}

    @property
    def preprocessor(self) -> PreprocessingBuilder:
        return self._preprocessor

    @property
    def cv(self) -> StratifiedKFold:
        return self._cv

    @property
    def primary_metric(self) -> str:
        return self._primary_metric

    @property
    def candidate_estimators(self) -> dict[str, BaseEstimator]:
        return {
            name: clone(estimator)
            for name, estimator in self._candidate_estimators.items()
        }

    def selection_estimator(self, name: str) -> BaseEstimator:
        """Return the unfitted full selection procedure for nested OOF use."""
        if name not in self._selection_estimators:
            raise KeyError(f"Unknown model selection procedure: {name}")
        return clone(self._selection_estimators[name])

    @staticmethod
    def _model_rationales() -> dict[str, str]:
        return {
            "Dummy majority": (
                "Provides an empirical majority-class benchmark calculated "
                "from the current training folds."
            ),
            "Logistic regression": (
                "Offers a regularized, interpretable linear multiclass baseline."
            ),
            "Random forest": (
                "Captures nonlinear interactions and is robust to mixed feature effects."
            ),
            "Gradient boosting": (
                "Builds sequential nonlinear corrections and often performs strongly "
                "on tabular data."
            ),
        }

    def _metrics_from_predictions(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        *,
        labels: list[str],
    ) -> dict[str, object]:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
        )
        metrics: dict[str, object] = {
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            ),
            "dropout_recall": recall_score(
                y_true,
                y_pred,
                labels=["Dropout"],
                average="macro",
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(
                y_true, y_pred, labels=labels
            ).tolist(),
        }
        for index, label in enumerate(labels):
            key = label.lower()
            metrics[f"{key}_precision"] = precision[index]
            metrics[f"{key}_recall"] = recall[index]
            metrics[f"{key}_f1"] = f1[index]
        return metrics

    @staticmethod
    def _validate_training_data(
        X: pd.DataFrame, y: pd.Series, *, context: str
    ) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"{context} features must be a pandas DataFrame.")
        if not isinstance(y, pd.Series):
            raise TypeError(f"{context} target must be a pandas Series.")
        if X.empty or y.empty:
            raise ValueError(f"{context} data must not be empty.")
        if len(X) != len(y):
            raise ValueError(f"{context} features and target must have equal length.")
        if y.isna().any():
            raise ValueError(f"{context} target must not contain missing values.")
        observed = set(y.unique())
        expected = set(TARGET_LABELS)
        if observed != expected:
            raise ValueError(
                f"{context} target classes must be {list(TARGET_LABELS)}; "
                f"observed {sorted(observed)}."
            )

    def _evaluate_oof(
        self,
        name: str,
        estimator: BaseEstimator,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        *,
        selected_parameters: Mapping[str, object],
    ) -> dict[str, object]:
        """Evaluate an estimator or search procedure on outer OOF folds."""
        predictions = cross_val_predict(
            estimator,
            X_train,
            y_train,
            cv=self._cv,
            method="predict",
            n_jobs=-1,
        )
        fold_scores = []
        for _, validation_indices in self._cv.split(X_train, y_train):
            fold_scores.append(
                f1_score(
                    y_train.iloc[validation_indices],
                    predictions[validation_indices],
                    labels=list(TARGET_LABELS),
                    average="macro",
                    zero_division=0,
                )
            )
        result = {
            "model": name,
            "rationale": self._model_rationales()[name],
            "selected_parameters": json.dumps(
                dict(selected_parameters), sort_keys=True, default=str
            ),
            "cv_mean_macro_f1": float(np.mean(fold_scores)),
            "cv_std_macro_f1": float(np.std(fold_scores)),
            "evaluation_method": "nested_oof"
            if isinstance(estimator, (GridSearchCV, RandomizedSearchCV))
            else "oof",
        }
        result.update(
            self._metrics_from_predictions(
                y_train, predictions, labels=list(TARGET_LABELS)
            )
        )
        result["confusion_matrix"] = json.dumps(result["confusion_matrix"])
        return result

    def compare_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        *,
        quick: bool = False,
    ) -> pd.DataFrame:
        """Tune model families and compare their full selection procedures."""
        self._validate_training_data(X_train, y_train, context="Training")
        rows: list[dict[str, object]] = []
        self._candidate_estimators.clear()
        self._selection_estimators.clear()

        dummy = self._preprocessor.build_pipeline(
            DummyClassifier(strategy="most_frequent")
        )
        rows.append(
            self._evaluate_oof(
                "Dummy majority",
                dummy,
                X_train,
                y_train,
                selected_parameters={"strategy": "most_frequent"},
            )
        )
        self._candidate_estimators["Dummy majority"] = dummy
        self._selection_estimators["Dummy majority"] = dummy

        logistic = self._preprocessor.build_pipeline(
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=self._random_state,
            )
        )
        logistic_search = GridSearchCV(
            logistic,
            param_grid={
                "model__C": [0.05, 0.1, 0.5, 1.0, 5.0]
                if not quick
                else [0.1, 1.0]
            },
            scoring=self._primary_metric,
            refit=True,
            cv=self._cv,
            n_jobs=-1,
            return_train_score=False,
        )
        logistic_search.fit(X_train, y_train)
        rows.append(
            self._evaluate_oof(
                "Logistic regression",
                logistic_search,
                X_train,
                y_train,
                selected_parameters=logistic_search.best_params_,
            )
        )
        self._candidate_estimators[
            "Logistic regression"
        ] = logistic_search.best_estimator_
        self._selection_estimators["Logistic regression"] = logistic_search

        forest = self._preprocessor.build_pipeline(
            RandomForestClassifier(
                class_weight="balanced",
                random_state=self._random_state,
                n_jobs=-1,
            )
        )
        forest_space = (
            {
                "model__n_estimators": [20, 40],
                "model__max_depth": [None, 8],
                "model__min_samples_leaf": [1, 2],
                "model__max_features": ["sqrt"],
            }
            if quick
            else {
                "model__n_estimators": [200, 400, 700],
                "model__max_depth": [None, 8, 14, 22],
                "model__min_samples_leaf": [1, 2, 4, 8],
                "model__max_features": ["sqrt", 0.5, None],
            }
        )
        forest_search = RandomizedSearchCV(
            forest,
            param_distributions=forest_space,
            n_iter=2 if quick else 16,
            scoring=self._primary_metric,
            refit=True,
            cv=self._cv,
            random_state=self._random_state,
            n_jobs=-1,
            return_train_score=False,
        )
        forest_search.fit(X_train, y_train)
        rows.append(
            self._evaluate_oof(
                "Random forest",
                forest_search,
                X_train,
                y_train,
                selected_parameters=forest_search.best_params_,
            )
        )
        self._candidate_estimators["Random forest"] = forest_search.best_estimator_
        self._selection_estimators["Random forest"] = forest_search

        boosting = self._preprocessor.build_pipeline(
            HistGradientBoostingClassifier(
                class_weight="balanced",
                random_state=self._random_state,
            )
        )
        boosting_space = (
            {
                "model__learning_rate": [0.05, 0.1],
                "model__max_iter": [30, 60],
                "model__max_leaf_nodes": [15, 31],
                "model__min_samples_leaf": [5, 10],
                "model__l2_regularization": [0.0, 0.1],
            }
            if quick
            else {
                "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
                "model__max_iter": [100, 200, 350],
                "model__max_leaf_nodes": [15, 31, 63],
                "model__min_samples_leaf": [10, 20, 40],
                "model__l2_regularization": [0.0, 0.1, 1.0, 5.0],
            }
        )
        boosting_search = RandomizedSearchCV(
            boosting,
            param_distributions=boosting_space,
            n_iter=2 if quick else 16,
            scoring=self._primary_metric,
            refit=True,
            cv=self._cv,
            random_state=self._random_state,
            n_jobs=-1,
            return_train_score=False,
        )
        boosting_search.fit(X_train, y_train)
        rows.append(
            self._evaluate_oof(
                "Gradient boosting",
                boosting_search,
                X_train,
                y_train,
                selected_parameters=boosting_search.best_params_,
            )
        )
        self._candidate_estimators[
            "Gradient boosting"
        ] = boosting_search.best_estimator_
        self._selection_estimators["Gradient boosting"] = boosting_search

        results = pd.DataFrame(rows).sort_values(
            "cv_mean_macro_f1", ascending=False
        )
        return results.reset_index(drop=True)

    def select_model(self, comparison: pd.DataFrame) -> tuple[str, BaseEstimator]:
        """Lock the candidate with the highest nested OOF macro-F1."""
        if comparison.empty:
            raise ValueError("Model comparison is empty.")
        required = {"model", "cv_mean_macro_f1"}
        if not required.issubset(comparison.columns):
            raise ValueError(
                f"Model comparison must contain columns: {sorted(required)}"
            )
        name = str(comparison.iloc[0]["model"])
        if name not in self._candidate_estimators:
            raise ValueError(f"No fitted candidate is stored for model: {name}")
        return name, clone(self._candidate_estimators[name])

    def tune_dropout_threshold(
        self,
        selection_estimator: BaseEstimator,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        *,
        minimum_recall: float = 0.75,
    ) -> tuple[float | None, pd.DataFrame]:
        """Tune a Dropout override from nested OOF probabilities only."""
        if (
            isinstance(y_train, pd.Series)
            and "Dropout" not in set(y_train.dropna())
        ):
            raise ValueError("Threshold tuning requires the Dropout class.")
        self._validate_training_data(X_train, y_train, context="Threshold tuning")
        if (
            isinstance(minimum_recall, bool)
            or not isinstance(minimum_recall, Real)
            or not 0 <= float(minimum_recall) <= 1
        ):
            raise ValueError("minimum_recall must be between 0 and 1.")
        probabilities = cross_val_predict(
            selection_estimator,
            X_train,
            y_train,
            cv=self._cv,
            method="predict_proba",
            n_jobs=-1,
        )
        classes = np.asarray(TARGET_LABELS)
        dropout_index = int(np.where(classes == "Dropout")[0][0])
        rows: list[dict[str, float]] = []

        for threshold in np.round(np.arange(0.20, 0.71, 0.02), 2):
            predictions = classes[np.argmax(probabilities, axis=1)]
            predictions = predictions.copy()
            predictions[probabilities[:, dropout_index] >= threshold] = "Dropout"
            rows.append(
                {
                    "threshold": float(threshold),
                    "macro_f1": f1_score(
                        y_train, predictions, average="macro", zero_division=0
                    ),
                    "dropout_recall": recall_score(
                        y_train,
                        predictions,
                        labels=["Dropout"],
                        average="macro",
                        zero_division=0,
                    ),
                }
            )

        table = pd.DataFrame(rows)
        eligible = table[table["dropout_recall"] >= float(minimum_recall)]
        if eligible.empty:
            return None, table
        best = eligible.sort_values(
            ["macro_f1", "threshold"], ascending=[False, False]
        ).iloc[0]
        return float(best["threshold"]), table

    def missing_indicator_sensitivity(
        self,
        selected_pipeline: BaseEstimator,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> pd.DataFrame:
        """Compare the locked model with and without missingness indicators."""
        with_indicator = clone(selected_pipeline)
        without_indicator = clone(selected_pipeline).set_params(
            preprocessing__numeric__imputer__add_indicator=False
        )
        with_scores = cross_val_score(
            with_indicator,
            X_train,
            y_train,
            cv=self._cv,
            scoring=self._primary_metric,
            n_jobs=-1,
        )
        without_scores = cross_val_score(
            without_indicator,
            X_train,
            y_train,
            cv=self._cv,
            scoring=self._primary_metric,
            n_jobs=-1,
        )
        result = pd.DataFrame(
            {
                "configuration": [
                    "Median + missing indicator",
                    "Median imputation only",
                ],
                "mean_macro_f1": [with_scores.mean(), without_scores.mean()],
                "std_macro_f1": [with_scores.std(), without_scores.std()],
            }
        )
        result["difference_from_indicator_model"] = (
            result["mean_macro_f1"] - with_scores.mean()
        )
        return result

    @staticmethod
    def _predict_with_threshold(
        estimator: BaseEstimator,
        X: pd.DataFrame,
        threshold: float | None,
    ) -> np.ndarray:
        if threshold is None:
            return estimator.predict(X)
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, Real)
            or not 0 <= float(threshold) <= 1
        ):
            raise ValueError("threshold must be between 0 and 1.")
        probabilities = estimator.predict_proba(X)
        classes = np.asarray(estimator.named_steps["model"].classes_)
        if "Dropout" not in classes:
            raise ValueError("Threshold prediction requires the Dropout class.")
        predictions = classes[np.argmax(probabilities, axis=1)]
        dropout_index = int(np.where(classes == "Dropout")[0][0])
        predictions = predictions.copy()
        predictions[probabilities[:, dropout_index] >= threshold] = "Dropout"
        return predictions

    def final_evaluation(
        self,
        fitted_pipeline: BaseEstimator,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        *,
        threshold: float | None = None,
    ) -> dict[str, object]:
        """Evaluate the locked fitted model exactly once on the holdout."""
        if not isinstance(X_test, pd.DataFrame) or not isinstance(y_test, pd.Series):
            raise TypeError("Holdout features and target must be pandas objects.")
        if X_test.empty or y_test.empty:
            raise ValueError("Holdout data must not be empty.")
        if len(X_test) != len(y_test):
            raise ValueError("Holdout features and target must have equal length.")
        if y_test.isna().any():
            raise ValueError("Holdout target must not contain missing values.")
        unexpected = sorted(set(y_test) - set(TARGET_LABELS))
        if unexpected:
            raise ValueError(f"Holdout target contains unknown classes: {unexpected}")

        labels = list(TARGET_LABELS)
        predictions = self._predict_with_threshold(
            fitted_pipeline, X_test, threshold
        )
        metrics = self._metrics_from_predictions(
            y_test, predictions, labels=labels
        )
        metrics["classification_report"] = classification_report(
            y_test,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0,
        )
        metrics["threshold"] = threshold
        metrics["predictions"] = predictions.tolist()
        return metrics

    @staticmethod
    def subgroup_checks(
        test_frame: pd.DataFrame,
        y_true: pd.Series,
        predictions: np.ndarray,
        *,
        minimum_group_size: int = 30,
    ) -> pd.DataFrame:
        """Report descriptive subgroup metrics without making fairness claims."""
        if not isinstance(test_frame, pd.DataFrame):
            raise TypeError("test_frame must be a pandas DataFrame.")
        if not isinstance(y_true, pd.Series):
            raise TypeError("y_true must be a pandas Series.")
        predictions = np.asarray(predictions)
        if predictions.ndim != 1:
            raise ValueError("predictions must be one-dimensional.")
        if len(test_frame) != len(y_true) or len(y_true) != len(predictions):
            raise ValueError(
                "test_frame, y_true, and predictions must have equal length."
            )
        if (
            isinstance(minimum_group_size, bool)
            or not isinstance(minimum_group_size, (int, np.integer))
            or minimum_group_size <= 0
        ):
            raise ValueError("minimum_group_size must be a positive integer.")
        missing_columns = sorted(set(SUBGROUP_COLUMNS) - set(test_frame.columns))
        if missing_columns:
            raise ValueError(
                f"Subgroup columns are missing: {missing_columns}"
            )
        if y_true.isna().any():
            raise ValueError("y_true must not contain missing values.")
        unexpected = sorted(set(y_true) - set(TARGET_LABELS))
        if unexpected:
            raise ValueError(f"y_true contains unknown classes: {unexpected}")

        rows: list[dict[str, object]] = []
        for column in SUBGROUP_COLUMNS:
            for value in sorted(test_frame[column].dropna().unique()):
                mask = test_frame[column].eq(value).to_numpy()
                group_size = int(mask.sum())
                rows.append(
                    {
                        "feature": column,
                        "value": int(value),
                        "n": group_size,
                        "small_sample_warning": group_size < minimum_group_size,
                        "accuracy": accuracy_score(
                            y_true.iloc[np.where(mask)[0]],
                            predictions[mask],
                        ),
                        "macro_f1": f1_score(
                            y_true.iloc[np.where(mask)[0]],
                            predictions[mask],
                            labels=list(TARGET_LABELS),
                            average="macro",
                            zero_division=0,
                        ),
                        "dropout_recall": recall_score(
                            y_true.iloc[np.where(mask)[0]],
                            predictions[mask],
                            labels=["Dropout"],
                            average="macro",
                            zero_division=0,
                        ),
                    }
                )
        return pd.DataFrame(rows)

