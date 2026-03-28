"""
FeatureEngineer: Creates domain-specific agronomic features.

Key transformations:
- Time-series lag features (e.g., rainfall last month)
- Growing Degree Days (GDD) — industry standard for predicting crop development
- Simulated NDVI (Normalized Difference Vegetation Index) from temperature/rainfall proxy
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__, log_file="logs/pipeline.log")


class FeatureEngineer:
    """
    Generates advanced agronomic features for crop yield prediction.

    All methods return a new DataFrame (never mutate in place) so they can be
    chained safely inside a pipeline.
    """

    def __init__(
        self,
        date_col: str = "date",
        lag_columns: list[str] | None = None,
        lag_periods: list[int] | None = None,
        t_base: float = 10.0,
    ) -> None:
        """
        Args:
            date_col: Name of the datetime column for sorting.
            lag_columns: Columns on which to create lag features.
            lag_periods: Number-of-period lags to compute (e.g., [1, 3, 6]).
            t_base: Base temperature (°C) for GDD calculation (default 10°C).
        """
        self.date_col = date_col
        self.lag_columns: list[str] = lag_columns or ["rainfall_mm", "temperature_max_c", "humidity_pct"]
        self.lag_periods: list[int] = lag_periods or [1, 3, 6]
        self.t_base = t_base

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature-engineering steps sequentially."""
        logger.info("Starting feature engineering …")
        df = df.copy()

        if self.date_col in df.columns:
            df = df.sort_values(self.date_col).reset_index(drop=True)

        df = self._add_calendar_features(df)
        df = self._add_lag_features(df)
        df = self._add_rolling_features(df)
        df = self._add_gdd(df)
        df = self._add_ndvi_proxy(df)

        # Drop rows that are entirely NaN due to lag creation (first N rows)
        initial = len(df)
        df = df.dropna(subset=[c for c in df.columns if "lag" in c or "rolling" in c], how="all")
        dropped = initial - len(df)
        if dropped:
            logger.info(f"Dropped {dropped} rows with leading NaNs after feature engineering")

        logger.info(f"Feature engineering complete. Final shape: {df.shape}")
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Private feature-creation helpers
    # ------------------------------------------------------------------

    def _add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract month, season, and year from the date column."""
        if self.date_col not in df.columns:
            logger.warning(f"Date column '{self.date_col}' not found; skipping calendar features")
            return df

        df["month"] = df[self.date_col].dt.month
        df["year"] = df[self.date_col].dt.year
        df["quarter"] = df[self.date_col].dt.quarter

        # Agronomic season: Kharif (Jun-Nov) = 1, Rabi (Dec-May) = 0
        df["is_kharif_season"] = df["month"].between(6, 11).astype(int)

        logger.debug("Calendar features added: month, year, quarter, is_kharif_season")
        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-series lag features.

        For example, lag=1 on 'rainfall_mm' creates 'rainfall_mm_lag_1'
        representing last month's rainfall — a critical predictor for
        carryover soil moisture.
        """
        for col in self.lag_columns:
            if col not in df.columns:
                logger.warning(f"Lag column '{col}' not in DataFrame; skipping")
                continue
            for lag in self.lag_periods:
                feature_name = f"{col}_lag_{lag}"
                df[feature_name] = df[col].shift(lag)
                logger.debug(f"Created lag feature: {feature_name}")

        return df

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rolling-window statistics (mean & std) over 3 and 6 periods.

        These capture medium-term climate trends rather than point-in-time values.
        """
        windows = [3, 6]
        for col in self.lag_columns:
            if col not in df.columns:
                continue
            for w in windows:
                df[f"{col}_rolling_mean_{w}"] = df[col].rolling(window=w, min_periods=1).mean()
                df[f"{col}_rolling_std_{w}"] = df[col].rolling(window=w, min_periods=1).std().fillna(0)

        logger.debug("Rolling mean/std features added")
        return df

    def _add_gdd(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Growing Degree Days (GDD) calculation.

        GDD = max(0, ((T_max + T_min) / 2) - T_base)

        GDD is the industry-standard metric for tracking crop phenological
        development. Accumulated GDD drives stage transitions (germination →
        vegetative → flowering → maturity).
        """
        t_max_col = "temperature_max_c"
        t_min_col = "temperature_min_c"

        if t_max_col not in df.columns or t_min_col not in df.columns:
            logger.warning(
                "Temperature columns not found; GDD feature skipped. "
                f"Expected '{t_max_col}' and '{t_min_col}'"
            )
            return df

        df["gdd"] = ((df[t_max_col] + df[t_min_col]) / 2 - self.t_base).clip(lower=0)

        # Cumulative GDD within each crop year (calendar year proxy)
        if "year" in df.columns:
            df["gdd_cumulative"] = df.groupby("year")["gdd"].cumsum()
        else:
            df["gdd_cumulative"] = df["gdd"].cumsum()

        logger.info(f"GDD calculated (T_base={self.t_base}°C). Mean GDD: {df['gdd'].mean():.2f}")
        return df

    def _add_ndvi_proxy(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Simulated NDVI proxy.

        Real NDVI requires satellite imagery. In its absence, agronomists use
        a temperature-humidity-rainfall composite as a greenness proxy:

            NDVI_proxy = tanh(rainfall_normalized) * (1 - stress_factor)

        This synthetic feature is useful when satellite data isn't available
        and still captures vegetation response to climate inputs.
        """
        required = {"rainfall_mm", "temperature_max_c", "humidity_pct"}
        if not required.issubset(df.columns):
            logger.warning("Cannot compute NDVI proxy: missing required columns")
            return df

        # Normalize rainfall to [0, 1] range using percentile clipping
        rain_norm = (df["rainfall_mm"] - df["rainfall_mm"].min()) / (
            df["rainfall_mm"].max() - df["rainfall_mm"].min() + 1e-9
        )

        # Heat stress: crops stressed when temperature > 35°C
        heat_stress = ((df["temperature_max_c"] - 35) / 10).clip(0, 1)

        # Moisture supply from humidity
        humidity_norm = df["humidity_pct"] / 100.0

        df["ndvi_proxy"] = (
            np.tanh(rain_norm * 3)
            * humidity_norm
            * (1 - 0.5 * heat_stress)
        ).clip(0, 1)

        logger.info(f"NDVI proxy added. Mean NDVI proxy: {df['ndvi_proxy'].mean():.4f}")
        return df
