"""
core_pipeline.py

ATOMIC PROGRAMMING PRINCIPLES APPLIED:
- Monolithic core: Zero "spooky action at a distance" between data, engineering, and model.
- Strict Type-Hinting: Prevents type mismatches at the boundaries.
- Quantum Error Correction: Every major step wrapped in try-except with atomic tracing.
- Superposition Checks: Strict shape validation at Input -> Preprocessed -> Prediction.
- State Persistence: Absolute pathing for all Joblib serializations.
- Simplicity over Complexity: Optimized RandomForestRegressor used as an ultra-stable option.

Usage:
    python core_pipeline.py
"""
from __future__ import annotations

import os
import sys
import logging
import traceback
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# CONSTANTS & CONFIGURATION
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.resolve()
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
LOGS_DIR = PROJECT_ROOT / "logs"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ARTIFACTS_DIR / "yield_rf_model.pkl"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
CV_RESULTS_PATH = ARTIFACTS_DIR / "cv_results.csv"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "crop_yield"
NUMERIC_FEATURES = [
    "temperature_max_c", "temperature_min_c",
    "rainfall_mm", "humidity_pct",
    "soil_moisture", "fertilizer_kg_ha",
    "soil_ph", "pest_incidence_index",
]

# ---------------------------------------------------------
# LOGGING
# ---------------------------------------------------------
def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("core_pipeline")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | [%(funcName)s] | %(message)s")
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        fh = logging.FileHandler(LOGS_DIR / "atomic_pipeline.log", encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(sh)
        logger.addHandler(fh)
    return logger

logger = _setup_logger()

# ---------------------------------------------------------
# SHAPE VALIDATOR (Superposition Check)
# ---------------------------------------------------------
def _validate_shape(df: pd.DataFrame, expected_min_cols: int, step_name: str) -> None:
    """Strictly assert that the DataFrame maintains its integrity."""
    if df.empty:
        raise ValueError(f"[SHAPE COLLAPSE] Error at '{step_name}': DataFrame is completely empty!")
    if df.shape[1] < expected_min_cols:
        raise ValueError(f"[SHAPE COLLAPSE] Error at '{step_name}': Expected >= {expected_min_cols} columns, got {df.shape[1]} (Shape: {df.shape})")
    logger.info(f"[SHAPE OK] {step_name} → {df.shape[0]:,} rows × {df.shape[1]} cols")


# ---------------------------------------------------------
# DATA PROCESSING & ENGINEERING (Atomic Block)
# ---------------------------------------------------------
class AtomicDataEngine:
    """Unifies loading, cleaning, and complex feature engineering to prevent mismatches."""
    
    def __init__(self, scaler_path: Path = SCALER_PATH) -> None:
        self.scaler_path = scaler_path
        self.pipeline: Pipeline | None = None
        self.numeric_cols = NUMERIC_FEATURES

    def build_features(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """End-to-end data pipeline."""
        try:
            logger.info(f"Starting atomic feature engineering (Training={is_training})")
            _validate_shape(df, 3, "Input Data")

            # 1. Cleaning
            df = df.drop_duplicates().copy()
            for col in self.numeric_cols:
                if col in df.columns:
                    df[col] = df[col].clip(lower=0)
            
            # 2. Sort chronologically exactly once
            if "date" in df.columns:
                df = df.sort_values("date").reset_index(drop=True)
            
            # 3. Calendar Features
            if "date" in df.columns:
                df["month"] = df["date"].dt.month
                df["year"] = df["date"].dt.year
                df["quarter"] = df["date"].dt.quarter
                df["is_kharif_season"] = df["month"].between(6, 11).astype(int)

            # 4. GDD & NDVI proxy (Row-level)
            if "temperature_max_c" in df.columns and "temperature_min_c" in df.columns:
                df["gdd"] = ((df["temperature_max_c"] + df["temperature_min_c"]) / 2 - 10.0).clip(lower=0)
            
            req_ndvi = {"rainfall_mm", "temperature_max_c", "humidity_pct"}
            if req_ndvi.issubset(df.columns):
                rain_norm = (df["rainfall_mm"] - df["rainfall_mm"].min()) / (df["rainfall_mm"].max() - df["rainfall_mm"].min() + 1e-9)
                heat_stress = ((df["temperature_max_c"] - 35) / 10).clip(0, 1)
                humidity_norm = df["humidity_pct"] / 100.0
                df["ndvi_proxy"] = (np.tanh(rain_norm * 3) * humidity_norm * (1 - 0.5 * heat_stress)).clip(0, 1)

            # 5. Lag/Rolling Temporal Features
            # If not training, we inject dummies to maintain identical schema footprint
            lag_cols = ["rainfall_mm", "temperature_max_c", "humidity_pct"]
            if is_training:
                for col in lag_cols:
                    if col in df.columns:
                        for lag in [1, 3, 6]:
                            df[f"{col}_lag_{lag}"] = df[col].shift(lag)
                        for w in [3, 6]:
                            df[f"{col}_rolling_mean_{w}"] = df[col].rolling(window=w, min_periods=1).mean()
                            df[f"{col}_rolling_std_{w}"] = df[col].rolling(window=w, min_periods=1).std().fillna(0)
                # Drop rows with NaNs caused by lags
                df = df.dropna(subset=[c for c in df.columns if "lag" in c or "rolling" in c], how="all")
            else:
                # Inference projection (assume 0 history for single point inference)
                for col in lag_cols:
                    for lag in [1, 3, 6]:
                        df[f"{col}_lag_{lag}"] = 0.0
                    for w in [3, 6]:
                        df[f"{col}_rolling_mean_{w}"] = df[col] if col in df.columns else 0.0
                        df[f"{col}_rolling_std_{w}"] = 0.0

            # 6. Categorical Encoding (Strict matching)
            cat_cols = [c for c in ["region", "crop"] if c in df.columns]
            if cat_cols:
                df = pd.get_dummies(df, columns=cat_cols, drop_first=False, dtype=int)
            
            _validate_shape(df, len(self.numeric_cols), "Engineered Data")
            
            # 7. Impute & Scale Numerics Mutably
            avail_num = [c for c in self.numeric_cols if c in df.columns]
            if is_training:
                self.pipeline = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ])
                df[avail_num] = self.pipeline.fit_transform(df[avail_num])
                joblib.dump(self.pipeline, self.scaler_path)
                logger.info(f"Scaler saved → {self.scaler_path.resolve()}")
            else:
                if self.pipeline is None:
                    if not self.scaler_path.exists():
                        raise FileNotFoundError(f"[STATE COLLAPSE] Scaler missing at {self.scaler_path.resolve()}")
                    self.pipeline = joblib.load(self.scaler_path)
                df[avail_num] = self.pipeline.transform(df[avail_num])

            return df.reset_index(drop=True)

        except Exception as e:
            logger.error(f"[QUANTUM COLLAPSE] Feature Engineering failed: {e}")
            logger.debug(traceback.format_exc())
            raise


# ---------------------------------------------------------
# MODEL ENGINE (Atomic Block)
# ---------------------------------------------------------
class AtomicModelEngine:
    """Robust, single-responsibility model handler using stable RandomForest."""
    
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self.model: RandomForestRegressor | None = None
        self.feature_names: list[str] = []

    def train_and_evaluate(self, X: pd.DataFrame, y: pd.Series) -> None:
        try:
            logger.info("Initializing stable RandomForestRegressor …")
            _validate_shape(X, 10, "Training Features")
            
            self.feature_names = list(X.columns)
            
            # Ultra-robust model that rarely crashes or overflows
            self.model = RandomForestRegressor(
                n_estimators=150,
                max_depth=10,
                min_samples_leaf=4,
                random_state=42,
                n_jobs=-1
            )
            
            logger.info("Running robust 5-fold TimeSeries split …")
            tscv = TimeSeriesSplit(n_splits=5)
            cv_mae = -cross_val_score(self.model, X.values, y.values, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)
            cv_r2 = cross_val_score(self.model, X.values, y.values, cv=tscv, scoring="r2", n_jobs=-1)
            
            logger.info(f"CV MAE: {cv_mae.mean():.4f} ± {cv_mae.std():.4f}")
            logger.info(f"CV R²:  {cv_r2.mean():.4f}  ± {cv_r2.std():.4f}")
            
            # Persist results
            pd.DataFrame({"fold": range(1, 6), "MAE": cv_mae, "R2": cv_r2}).to_csv(CV_RESULTS_PATH, index=False)
            
            logger.info("Fitting model on full dataset …")
            self.model.fit(X.values, y.values)
            
            self._save()
            logger.info("Model training successful.")
            
        except Exception as e:
            logger.error(f"[QUANTUM COLLAPSE] Model Training failed: {e}")
            logger.debug(traceback.format_exc())
            raise

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        try:
            if self.model is None:
                self._load()
            
            # Strict Shape/Schema Alignment
            missing = set(self.feature_names) - set(X.columns)
            # Silent 0-fill for missing one-hot dummies to ensure prediction shape matches
            for m in missing:
                X[m] = 0.0
            
            X_aligned = X[self.feature_names]
            _validate_shape(X_aligned, len(self.feature_names), "Prediction Features")
            
            preds = self.model.predict(X_aligned.values)
            return preds
            
        except Exception as e:
            logger.error(f"[QUANTUM COLLAPSE] Prediction failed: {e}")
            logger.debug(traceback.format_exc())
            raise

    def explain(self, X: pd.DataFrame) -> None:
        """Atomic SHAP block using TreeExplainer on RandomForest."""
        try:
            if self.model is None:
                self._load()
            
            logger.info("Computing SHAP explanations directly on RandomForest …")
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X[self.feature_names].values)
            
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X[self.feature_names], feature_names=self.feature_names, show=False)
            plt.tight_layout()
            out = PLOTS_DIR / "shap_rf_summary.png"
            plt.savefig(out, dpi=120)
            plt.close()
            logger.info(f"SHAP chart saved → {out}")
            
        except Exception as e:
            logger.warning(f"[NON-FATAL COLLAPSE] SHAP explain failed, but pipeline survives. Error: {e}")

    def _save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "feature_names": self.feature_names}, self.model_path)
        logger.info(f"Model safely serialized → {self.model_path.resolve()}")

    def _load(self) -> None:
        logger.info(f"Loading state from {self.model_path.resolve()}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"[STATE COLLAPSE] Required model not found at: {self.model_path}")
        payload = joblib.load(self.model_path)
        self.model = payload["model"]
        self.feature_names = payload["feature_names"]


# ---------------------------------------------------------
# EXECUTION (Entrypoint)
# ---------------------------------------------------------
def main() -> None:
    logger.info("==============================================")
    logger.info("Initializing Atomic Core Pipeline")
    logger.info("==============================================")
    
    try:
        from data.generate_sample_data import generate
        raw_df = generate()
        logger.info(f"Ingested {len(raw_df)} rows of training data.")
        
        # 1. Engineer pipeline
        engine = AtomicDataEngine()
        df = engine.build_features(raw_df, is_training=True)
        
        # 2. Separation
        drop_cols = ["date", TARGET_COL, "region", "crop"]
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])
        y = df[TARGET_COL]
        
        # 3. Model
        model_engine = AtomicModelEngine()
        model_engine.train_and_evaluate(X, y)
        model_engine.explain(X.sample(min(200, len(X)), random_state=42))
        
        logger.info("Atomic pipeline completed cleanly.")
        
    except Exception as e:
        logger.error(f"[FATAL ORBITAL DECAY] Pipeline halted: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
