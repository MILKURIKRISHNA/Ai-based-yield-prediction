"""
DataProcessor: Handles raw data loading, cleaning, and feature scaling.
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
from pathlib import Path

from utils.logger import get_logger

logger = get_logger(__name__, log_file="logs/pipeline.log")


class DataProcessor:
    """
    Responsible for ingesting, cleaning, and scaling raw agronomic data.

    Attributes:
        numeric_features (list[str]): Column names to be scaled.
        scaler_path (Path): Where the fitted scaler is saved/loaded from.
        _pipeline (Pipeline | None): Fitted sklearn pipeline.
    """

    def __init__(
        self,
        numeric_features: list[str] | None = None,
        scaler_path: str = "artifacts/scaler.pkl",
    ) -> None:
        self.numeric_features = numeric_features or []
        self.scaler_path = Path(scaler_path)
        self._pipeline: Pipeline | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_csv(self, filepath: str) -> pd.DataFrame:
        """Load raw data from a CSV file with basic type inference."""
        logger.info(f"Loading data from {filepath}")
        try:
            df = pd.read_csv(filepath, parse_dates=["date"], infer_datetime_format=True)
            logger.info(f"Loaded {len(df):,} rows × {df.shape[1]} columns")
            return df
        except FileNotFoundError:
            logger.error(f"File not found: {filepath}")
            raise
        except Exception as exc:
            logger.exception(f"Unexpected error while loading CSV: {exc}")
            raise

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply data-quality rules:
        - Drop fully duplicate rows
        - Clip physically impossible values (negative rainfall / yield)
        - Log summary of missing data
        """
        logger.info("Starting data cleaning …")
        initial_rows = len(df)

        df = df.drop_duplicates()
        logger.info(f"Dropped {initial_rows - len(df)} duplicate rows")

        # Clip non-negative agronomic columns
        non_negative_cols = [
            c for c in df.columns
            if any(kw in c.lower() for kw in ("rainfall", "yield", "temperature", "humidity", "ndvi", "gdd"))
        ]
        for col in non_negative_cols:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                clipped = (df[col] < 0).sum()
                df[col] = df[col].clip(lower=0)
                if clipped:
                    logger.warning(f"Clipped {clipped} negative values in '{col}'")

        # Log missing-value report
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if not missing.empty:
            logger.warning(f"Missing values detected:\n{missing.to_string()}")
        else:
            logger.info("No missing values detected")

        logger.info(f"Clean dataset: {len(df):,} rows")
        return df.reset_index(drop=True)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit a median-imputation + standard-scaling pipeline on numeric_features
        and transform the DataFrame in place (returns copy).
        """
        if not self.numeric_features:
            logger.warning("No numeric_features specified; skipping scaling")
            return df.copy()

        logger.info(f"Fitting scaler on {len(self.numeric_features)} features …")
        feat_cols = [c for c in self.numeric_features if c in df.columns]
        missing_cols = set(self.numeric_features) - set(feat_cols)
        if missing_cols:
            logger.warning(f"Features not found in DataFrame, skipping: {missing_cols}")

        self._pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        df = df.copy()
        df[feat_cols] = self._pipeline.fit_transform(df[feat_cols])
        self._save_pipeline()
        logger.info("Scaler fitted and applied")
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply a previously fitted pipeline to new data (inference path)."""
        if self._pipeline is None:
            self._load_pipeline()

        feat_cols = [c for c in self.numeric_features if c in df.columns]
        df = df.copy()
        df[feat_cols] = self._pipeline.transform(df[feat_cols])
        return df

    def inverse_transform_target(self, values: np.ndarray) -> np.ndarray:
        """
        If yield was scaled as part of numeric_features, invert it.
        Call only when 'crop_yield' is in numeric_features.
        """
        if self._pipeline is None:
            self._load_pipeline()
        scaler: StandardScaler = self._pipeline.named_steps["scaler"]
        yield_idx = self.numeric_features.index("crop_yield")
        mean = scaler.mean_[yield_idx]
        std = scaler.scale_[yield_idx]
        return values * std + mean

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _save_pipeline(self) -> None:
        self.scaler_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._pipeline, self.scaler_path)
        logger.info(f"Scaler saved → {self.scaler_path}")

    def _load_pipeline(self) -> None:
        logger.info(f"Loading scaler from {self.scaler_path}")
        try:
            self._pipeline = joblib.load(self.scaler_path)
        except FileNotFoundError:
            logger.error("Scaler artifact not found. Run training first.")
            raise
