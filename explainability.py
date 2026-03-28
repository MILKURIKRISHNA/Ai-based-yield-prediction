"""
Explainability: SHAP-based model interpretability for crop yield predictions.

Generates SHAP summary plots and per-prediction force plots so that agronomists
and stakeholders can understand WHICH features drove a specific yield estimate.

Strategy
--------
The modern ``shap.Explainer`` (auto-selects the fastest compatible algorithm)
is used as the primary path.  For sklearn StackingRegressors it falls back to
the internal XGBoost base learner via ``shap.TreeExplainer`` for efficiency and
reliability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server environments
import matplotlib.pyplot as plt
import shap
from pathlib import Path

from utils.logger import get_logger

logger = get_logger(__name__, log_file="logs/pipeline.log")

_PLOTS_DIR = Path("artifacts/plots")


class Explainability:
    """
    Wraps SHAP to provide global and local explanations for the stacking model.

    Uses ``shap.Explainer`` (universal, algorithm-agnostic API) which auto-
    selects ``TreeExplainer`` for tree-based models, giving the fastest and
    most accurate SHAP values.  For sklearn's StackingRegressor wrapper it
    extracts the named base learner (default ``"xgboost"``) and explains that,
    since the meta-learner layer is a linear combiner of already-tree-shaped
    predictions.

    Notes
    -----
    sklearn's StackingRegressor doesn't expose a single tree structure, so we
    explain the sub-model that contributed most to variance — by default the
    XGBoost base learner — which is interpretable and representative of the
    ensemble's logic.
    """

    def __init__(
        self,
        model,                    # Fitted StackingRegressor
        feature_names: list[str],
        plots_dir: str = str(_PLOTS_DIR),
        explainer_base: str = "xgboost",   # "xgboost" or "lightgbm"
    ) -> None:
        """
        Args:
            model: A fitted sklearn StackingRegressor.
            feature_names: Column names of the training feature matrix.
            plots_dir: Directory where plot PNGs are saved.
            explainer_base: Which base learner to explain ('xgboost' or 'lightgbm').
        """
        self.feature_names = feature_names
        self.plots_dir = Path(plots_dir)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # Extract the named base-learner from the stacking model
        self._base_model = self._extract_base_model(model, explainer_base)

        # Primary explainer uses the modern shap.Explainer universal API
        # which internally calls TreeExplainer for XGBoost/LightGBM.
        self._explainer: shap.Explainer | shap.TreeExplainer | None = None
        self._shap_values: np.ndarray | None = None
        self._shap_explanation: shap.Explanation | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """
        Compute SHAP values for a dataset using ``shap.Explainer``.

        ``shap.Explainer`` auto-detects the model type and delegates to the
        most efficient algorithm (``TreeExplainer`` for XGBoost/LightGBM).
        Falls back to ``shap.TreeExplainer`` directly if the model type is
        not auto-detected correctly.

        Args:
            X: Feature DataFrame used during model training or inference.

        Returns:
            SHAP values array of shape (n_samples, n_features).
        """
        logger.info(f"Computing SHAP values for {len(X):,} samples …")

        # shap.TreeExplainer is the optimal and reliable choice for XGBoost/
        # LightGBM native boosters. We use it directly here for compatibility
        # with SHAP 0.45.x. shap.Explainer (universal API) is architecturally
        # preferred but fails on native Booster objects in this SHAP version.
        logger.info("Using shap.TreeExplainer …")
        try:
            self._explainer = shap.TreeExplainer(self._base_model)
            self._shap_values = self._explainer.shap_values(X.values)
            self._shap_explanation = None
            logger.info(
                f"SHAP values computed via TreeExplainer. "
                f"Shape: {self._shap_values.shape}"
            )
            return self._shap_values
        except Exception as exc:
            logger.exception(f"SHAP computation failed: {exc}")
            raise

    def plot_summary(
        self,
        X: pd.DataFrame,
        max_display: int = 20,
        filename: str = "shap_summary_plot.png",
    ) -> Path:
        """
        Generate and save a SHAP summary (beeswarm) plot.

        The beeswarm plot shows:
        - Feature importance (vertical order by mean |SHAP|)
        - Feature effect on predictions (color: high=red, low=blue)
        - Spread of SHAP values across the dataset

        Supports both ``shap.Explanation`` objects (from shap.Explainer) and
        raw numpy arrays (from TreeExplainer fallback).

        Args:
            X: Feature DataFrame.
            max_display: Max features to show on the plot.
            filename: Output filename.

        Returns:
            Path to the saved PNG.
        """
        if self._shap_values is None:
            self.compute_shap_values(X)

        logger.info("Generating SHAP summary plot …")
        plt.figure(figsize=(12, 8))

        # Use shap.Explanation object for richer plots when available
        shap_data = self._shap_explanation if self._shap_explanation is not None else self._shap_values

        shap.summary_plot(
            shap_data,
            X,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
        )
        plt.title("SHAP Feature Importance — Crop Yield Prediction", fontsize=14, pad=15)
        plt.tight_layout()

        out_path = self.plots_dir / filename
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"SHAP summary plot saved → {out_path}")
        return out_path

    def plot_bar_importance(
        self,
        X: pd.DataFrame,
        filename: str = "shap_bar_importance.png",
    ) -> Path:
        """
        Generate a global bar chart of mean absolute SHAP values per feature.
        Cleaner than the beeswarm for non-technical stakeholder presentations.
        """
        if self._shap_values is None:
            self.compute_shap_values(X)

        mean_abs_shap = np.abs(self._shap_values).mean(axis=0)
        importance_df = (
            pd.DataFrame({"feature": self.feature_names, "importance": mean_abs_shap})
            .sort_values("importance", ascending=True)
            .tail(20)
        )

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(importance_df["feature"], importance_df["importance"], color="#2196F3")
        ax.set_xlabel("Mean |SHAP value|", fontsize=12)
        ax.set_title("Global Feature Importance (SHAP)", fontsize=14)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()

        out_path = self.plots_dir / filename
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"SHAP bar importance plot saved → {out_path}")
        return out_path

    def get_top_features(self, n: int = 10) -> pd.DataFrame:
        """
        Return a DataFrame of the top-N most impactful features.

        Useful for API responses where you need a JSON-serialisable explanation.
        """
        if self._shap_values is None:
            raise RuntimeError("Call compute_shap_values() first")

        mean_abs_shap = np.abs(self._shap_values).mean(axis=0)
        return (
            pd.DataFrame({"feature": self.feature_names, "mean_abs_shap": mean_abs_shap})
            .sort_values("mean_abs_shap", ascending=False)
            .head(n)
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_base_model(stacking_model, name: str):
        """
        Pull a named estimator out of the StackingRegressor and unwrap it
        to its native booster object so shap.TreeExplainer can process it.

        sklearn StackingRegressor API:
            - ``named_estimators_`` : dict {name -> fitted estimator}
            - ``estimators_``       : list of fitted estimators (positional)

        Unwrapping:
            - XGBRegressor  → .get_booster()   (returns xgboost.Booster)
            - LGBMRegressor → .booster_         (returns lightgbm.Booster)
            - Others        → returned as-is
        """
        try:
            # Prefer named_estimators_ dict (sklearn >= 0.22)
            if hasattr(stacking_model, "named_estimators_") and name in stacking_model.named_estimators_:
                chosen = stacking_model.named_estimators_[name]
                logger.info(f"Using '{name}' base learner for SHAP")
            elif stacking_model.estimators_:
                chosen = stacking_model.estimators_[0]
                logger.warning(
                    f"Base learner '{name}' not found in named_estimators_; "
                    f"using first estimator: {type(chosen).__name__}"
                )
            else:
                raise ValueError("StackingRegressor has no fitted estimators")

            # Unwrap to native booster so SHAP's TreeExplainer is compatible
            if hasattr(chosen, "get_booster"):          # XGBRegressor
                logger.info("Unwrapping XGBRegressor → native xgboost.Booster")
                return chosen.get_booster()
            if hasattr(chosen, "booster_"):             # LGBMRegressor
                logger.info("Unwrapping LGBMRegressor → native lightgbm.Booster")
                return chosen.booster_

            return chosen  # fallback: return sklearn wrapper as-is

        except AttributeError as exc:
            logger.error(f"Model does not appear to be a fitted StackingRegressor: {exc}")
            raise

