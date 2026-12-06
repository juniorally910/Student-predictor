"""Loading, deterministic cleaning, and splitting."""

import math
from numbers import Real
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import RANDOM_STATE, TARGET_COLUMN


class DataLoader:
    """Load the source CSV and create the single stratified holdout."""

    def __init__(self, path: str | Path, delimiter: str | None = None) -> None:
        if delimiter is not None and not isinstance(delimiter, str):
            raise TypeError("Delimiter must be a string or None.")
        if delimiter == "":
            raise ValueError("Delimiter must not be an empty string.")
        self._path = Path(path)
        self._delimiter = delimiter

    @property
    def path(self) -> Path:
        """Return the configured path without allowing mutation."""
        return self._path

    @property
    def delimiter(self) -> str | None:
        """Return the configured delimiter, or None when it is auto-detected."""
        return self._delimiter

    def load(self) -> pd.DataFrame:
        """Load and deterministically standardize the raw file."""
        if not self._path.is_file():
            raise FileNotFoundError(
                f"Data path does not exist or is not a file: {self._path}"
            )

        if self._delimiter is None:
            frame = pd.read_csv(
                self._path,
                sep=None,
                engine="python",
                encoding="utf-8-sig",
            )
        else:
            frame = pd.read_csv(
                self._path,
                sep=self._delimiter,
                encoding="utf-8-sig",
            )
        frame.columns = (
            frame.columns.str.strip()
            .str.replace("\ufeff", "", regex=False)
            .str.lower()
            .str.replace(r"\s+", "_", regex=True)
            .str.replace("/", "_", regex=False)
            .str.replace("'", "", regex=False)
            .str.replace("(", "", regex=False)
            .str.replace(")", "", regex=False)
        )
        frame = frame.rename(columns={"nacionality": "nationality"})

        text_columns = frame.select_dtypes(include=["object", "string"]).columns
        frame[text_columns] = frame[text_columns].apply(
            lambda column: column.str.strip()
        )
        return frame

    @staticmethod
    def split(
        frame: pd.DataFrame,
        *,
        target: str = TARGET_COLUMN,
        test_size: float = 0.20,
        random_state: int = RANDOM_STATE,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Create the only train/test row split used by the project."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame.")
        if frame.empty:
            raise ValueError("Cannot split an empty DataFrame.")
        if target not in frame.columns:
            raise KeyError(f"Target column is missing: {target}")
        if frame[target].isna().any():
            raise ValueError(f"Target column contains missing values: {target}")
        if isinstance(test_size, bool) or not isinstance(test_size, Real):
            raise TypeError("test_size must be a numeric proportion.")
        if not 0 < float(test_size) < 1:
            raise ValueError("test_size must be greater than 0 and less than 1.")

        class_counts = frame[target].value_counts()
        too_small = class_counts[class_counts < 2]
        if not too_small.empty:
            details = too_small.to_dict()
            raise ValueError(
                "Each target class needs at least two observations for "
                f"stratification; insufficient classes: {details}"
            )

        class_total = len(class_counts)
        test_rows = math.ceil(float(test_size) * len(frame))
        train_rows = len(frame) - test_rows
        if test_rows < class_total or train_rows < class_total:
            raise ValueError(
                "The requested test_size cannot place every target class in "
                f"both splits: {class_total} classes, {train_rows} training "
                f"rows, and {test_rows} test rows."
            )

        train_frame, test_frame = train_test_split(
            frame,
            test_size=test_size,
            random_state=random_state,
            stratify=frame[target],
        )
        return train_frame.copy(), test_frame.copy()
