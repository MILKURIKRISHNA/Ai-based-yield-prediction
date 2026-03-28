"""
YieldModel: Ensemble Stacking Regressor with TimeSeriesSplit cross-validation.

Architecture:
    Level 0 (Base Learners): XGBoostRegressor + LightGBMRegressor
    Level 1 (Meta Learner):  RidgeRegressor

TimeSeriesSplit is used to prevent data leakage — future data never
appears in the training fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from utils.logger import get_logger

logger = get_logger(__name__, log_file="logs/pipeline.log")

_MODEL_PATH = Path("artifacts/yield_model.pkl")
_CV_RESULTS_PATH = Path("artifacts/cv_results.csv")


class YieldModel:
    """
    Stacking ensemble for crop yield regression.

    The two base learners are tree-based gradient-boosted models that handle
    non-linear interactions well. Ridge as the meta-learner provides a stable,
    low-variance combination that rarely overfits.
    """

    def __init__(
        self,
        n_splits: int = 5,
        model_path: str = str(_MODEL_PATH),
        random_state: int = 42,
    ) -> None:
        self.n_splits = n_splits
        self.model_path = Path(model_path)
        self.random_state = random_state
        self.model: StackingRegressor | None = None
        self.feature_names_: list[str] = []
        self._cv_results: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Model construction
    # ------------------------------------------------------------------

    def _build_stacking_model(self) -> StackingRegressor:
        """Construct the two-level stacking regressor."""
        xgb = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=None,   # disabled for cross-val compat
            random_state=self.random_state,
            verbosity=0,
            n_jobs=-1,
        )

        lgbm = LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            verbose=-1,
            n_jobs=-1,
        )

        ridge_meta = Ridge(alpha=1.0)

        stacking = StackingRegressor(
            estimators=[("xgboost", xgb), ("lightgbm", lgbm)],
            final_estimator=ridge_meta,
            # NOTE: StackingRegressor uses cross_val_predict internally to build
            # out-of-fold predictions for the meta-learner. cross_val_predict
            # requires that every sample falls in exactly one test fold, which
            # TimeSeriesSplit can violate on some dataset sizes. We therefore
            # use a plain integer (k-fold) here. Time-series-aware evaluation
            # is handled separately in _run_cv() using TimeSeriesSplit.
            cv=self.n_splits,
            passthrough=False,
            n_jobs=-1,
        )
        return stacking

    # ------------------------------------------------------------------
    # Training & Evaluation
    # ------------------------------------------------------------------

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        evaluate: bool = True,
    ) -> "YieldModel":
        """
        Fit the stacking model with time-series cross-validation.

        Args:
            X_train: Feature matrix.
            y_train: Target column (crop yield).
            evaluate: If True, run CV and log metrics before final fit.

        Returns:
            self (for method chaining)
        """
        logger.info(f"Training on {X_train.shape[0]:,} samples × {X_train.shape[1]} features")
        self.feature_names_ = list(X_train.columns)
        self.model = self._build_stacking_model()

        if evaluate:
            self._run_cv(X_train, y_train)

        logger.info("Fitting final model on full training set …")
        self.model.fit(X_train.values, y_train.values)

        self._save()
        logger.info("Training complete ✓")
        return self

    def _run_cv(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Run TimeSeriesSplit CV and log MAE / RMSE / R² scores."""
        logger.info(f"Running {self.n_splits}-fold TimeSeriesSplit cross-validation …")
        tscv = TimeSeriesSplit(n_splits=self.n_splits)

        cv_mae = -cross_val_score(
            self.model, X.values, y.values,
            cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1
        )
        cv_rmse = np.sqrt(-cross_val_score(
            self.model, X.values, y.values,
            cv=tscv, scoring="neg_mean_squared_error", n_jobs=-1
        ))
        cv_r2 = cross_val_score(
            self.model, X.values, y.values,
            cv=tscv, scoring="r2", n_jobs=-1
        )

        self._cv_results = pd.DataFrame({
            "fold": range(1, self.n_splits + 1),
            "MAE": cv_mae,
            "RMSE": cv_rmse,
            "R2": cv_r2,
        })

        logger.info(
            f"CV Results → MAE: {cv_mae.mean():.4f} ± {cv_mae.std():.4f} | "
            f"RMSE: {cv_rmse.mean():.4f} ± {cv_rmse.std():.4f} | "
            f"R²: {cv_r2.mean():.4f} ± {cv_r2.std():.4f}"
        )

        _CV_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._cv_results.to_csv(_CV_RESULTS_PATH, index=False)
        logger.info(f"CV results saved → {_CV_RESULTS_PATH}")

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
        """Compute hold-out test metrics."""
        if self.model is None:
            raise RuntimeError("Model has not been trained yet. Call train() first.")

        preds = self.model.predict(X_test.values)
        metrics = {
            "MAE":  mean_absolute_error(y_test, preds),
            "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
            "R2":   r2_score(y_test, preds),
        }
        logger.info(
            f"Test metrics → MAE: {metrics['MAE']:.4f} | "
            f"RMSE: {metrics['RMSE']:.4f} | R²: {metrics['R2']:.4f}"
        )
        return metrics

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate yield predictions for new data.

        Args:
            X: Feature DataFrame (must match training schema).

        Returns:
            NumPy array of predicted yields (tonnes/hectare).
        """
        if self.model is None:
            self._load()

        # Align columns to training schema
        missing_cols = set(self.feature_names_) - set(X.columns)
        if missing_cols:
            raise ValueError(f"Input is missing required features: {missing_cols}")

        X_aligned = X[self.feature_names_]
        predictions = self.model.predict(X_aligned.values)
        logger.info(f"Generated {len(predictions)} predictions")
        return predictions

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "feature_names": self.feature_names_,
        }
        joblib.dump(payload, self.model_path)
        logger.info(f"Model saved → {self.model_path}")

    def _load(self) -> None:
        logger.info(f"Loading model from {self.model_path}")
        try:
            payload = joblib.load(self.model_path)
            self.model = payload["model"]
            self.feature_names_ = payload["feature_names"]
        except FileNotFoundError:
            logger.error(f"Model artifact not found at {self.model_path}. Run training first.")
            raise
