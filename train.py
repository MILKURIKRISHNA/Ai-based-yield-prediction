"""
train.py — End-to-end training pipeline for the Crop Yield Prediction System.

Steps:
    1. Generate (or load) training data
    2. Clean with DataProcessor
    3. Engineer features with FeatureEngineer
    4. Train the stacking ensemble with YieldModel
    5. Evaluate on hold-out test set
    6. Generate SHAP explanations and plots

Usage:
    python train.py
    python train.py --data data/crop_yield_data.csv --test-size 0.2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from data_processor import DataProcessor
from feature_engineer import FeatureEngineer
from yield_model import YieldModel
from explainability import Explainability
from utils.logger import get_logger

logger = get_logger("train", log_file="logs/pipeline.log")

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

TARGET_COL = "crop_yield"

NUMERIC_FEATURES = [
    "temperature_max_c", "temperature_min_c",
    "rainfall_mm", "humidity_pct",
    "soil_moisture", "fertilizer_kg_ha",
]

# Columns to exclude from model input (identifiers, dates, target)
DROP_COLS = ["date", "region", "crop", TARGET_COL]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Crop Yield Prediction model")
    parser.add_argument(
        "--data", type=str, default="data/crop_yield_data.csv",
        help="Path to the training CSV file"
    )
    parser.add_argument(
        "--test-size", type=float, default=0.15,
        help="Fraction of data to hold out for testing (default: 0.15)"
    )
    parser.add_argument(
        "--no-shap", action="store_true",
        help="Skip SHAP computation (faster training)"
    )
    return parser.parse_args()


def maybe_generate_data(filepath: str) -> None:
    """Auto-generate synthetic data if CSV doesn't exist."""
    if not Path(filepath).exists():
        logger.warning(f"Data file not found at '{filepath}'. Generating synthetic dataset …")
        from data.generate_sample_data import generate
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        df = generate()
        df.to_csv(filepath, index=False)
        logger.info(f"Synthetic data written → {filepath} ({len(df):,} rows)")


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode region and crop columns."""
    cat_cols = [c for c in ["region", "crop"] if c in df.columns]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=False, dtype=int)
        logger.info(f"One-hot encoded: {cat_cols}")
    return df


def main() -> None:
    args = parse_args()
    logger.info("=" * 60)
    logger.info("Crop Yield Prediction — Training Pipeline")
    logger.info("=" * 60)

    # ── Step 1: Load data ──────────────────────────────────────────
    maybe_generate_data(args.data)

    processor = DataProcessor(numeric_features=NUMERIC_FEATURES)
    raw_df = processor.load_csv(args.data)

    # ── Step 2: Clean ──────────────────────────────────────────────
    clean_df = processor.clean(raw_df)

    # ── Step 3: Feature Engineering ────────────────────────────────
    engineer = FeatureEngineer(
        date_col="date",
        lag_columns=["rainfall_mm", "temperature_max_c", "humidity_pct"],
        lag_periods=[1, 3, 6],
    )
    feat_df = engineer.fit_transform(clean_df)

    # Encode categorical columns AFTER feature engineering
    feat_df = encode_categoricals(feat_df)

    # ── Step 4: Prepare X / y ──────────────────────────────────────
    drop_cols_present = [c for c in DROP_COLS if c in feat_df.columns]
    feature_cols = [c for c in feat_df.columns if c not in drop_cols_present]

    feat_df = feat_df.dropna(subset=[TARGET_COL])
    X = feat_df[feature_cols]
    y = feat_df[TARGET_COL]

    logger.info(f"Final feature matrix: {X.shape[0]:,} rows × {X.shape[1]} features")
    logger.info(f"Target stats — mean: {y.mean():.3f}, std: {y.std():.3f}, min: {y.min():.3f}, max: {y.max():.3f}")

    # ── Step 5: Scale numeric features ────────────────────────────
    # Update processor to only scale columns that exist in X
    scale_cols = [c for c in NUMERIC_FEATURES if c in X.columns]
    processor.numeric_features = scale_cols
    X_scaled_df = processor.fit_transform(X.copy())  # returns scaled copy

    # ── Step 6: Train/Test split (chronological) ──────────────────
    split_idx = int(len(X_scaled_df) * (1 - args.test_size))
    X_train, X_test = X_scaled_df.iloc[:split_idx], X_scaled_df.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    logger.info(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    # ── Step 7: Train model ────────────────────────────────────────
    yield_model = YieldModel(n_splits=5)
    yield_model.train(X_train, y_train, evaluate=True)

    # ── Step 8: Evaluate on hold-out set ──────────────────────────
    test_metrics = yield_model.evaluate(X_test, y_test)
    logger.info(f"Hold-out test metrics: {test_metrics}")

    # ── Step 9: SHAP explanations ─────────────────────────────────
    if not args.no_shap:
        logger.info("Computing SHAP explanations …")
        explainer = Explainability(
            model=yield_model.model,
            feature_names=list(X_train.columns),
        )
        shap_vals = explainer.compute_shap_values(X_train)
        summary_path = explainer.plot_summary(X_train)
        bar_path = explainer.plot_bar_importance(X_train)
        top_features = explainer.get_top_features(n=10)

        logger.info(f"SHAP summary plot → {summary_path}")
        logger.info(f"SHAP bar plot     → {bar_path}")
        logger.info(f"\nTop 10 most impactful features:\n{top_features.to_string(index=False)}")
    else:
        logger.info("SHAP skipped (--no-shap flag set)")

    logger.info("=" * 60)
    logger.info("Training pipeline complete ✓")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
