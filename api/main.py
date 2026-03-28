"""
FastAPI application — Crop Yield Prediction API.

Endpoints:
    GET  /health          — Liveness probe
    POST /predict         — Single-row yield prediction
    GET  /features        — List of features the model expects
    GET  /docs            — Auto-generated Swagger UI (built-in)

Run with:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

Deploy with:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Ensure project root is on path when running via uvicorn from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.schemas import PredictionRequest, PredictionResponse, HealthResponse
from data_processor import DataProcessor
from feature_engineer import FeatureEngineer
from yield_model import YieldModel
from utils.logger import get_logger

logger = get_logger("api", log_file="logs/api.log")

# ─────────────────────────────────────────────
# Global model state (loaded once at startup)
# ─────────────────────────────────────────────

_model: YieldModel | None = None
_processor: DataProcessor | None = None
_engineer: FeatureEngineer | None = None

NUMERIC_FEATURES = [
    "temperature_max_c", "temperature_min_c",
    "rainfall_mm", "humidity_pct",
    "soil_moisture", "fertilizer_kg_ha",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML artifacts once at startup; release on shutdown."""
    global _model, _processor, _engineer

    logger.info("Loading ML artifacts …")
    try:
        _model = YieldModel()
        _model._load()

        _processor = DataProcessor(
            numeric_features=NUMERIC_FEATURES,
            scaler_path="artifacts/scaler.pkl",
        )
        _processor._load_pipeline()

        _engineer = FeatureEngineer(
            date_col="date",
            lag_columns=["rainfall_mm", "temperature_max_c", "humidity_pct"],
            lag_periods=[1, 3, 6],
        )
        logger.info("All artifacts loaded successfully ✓")
    except FileNotFoundError as exc:
        logger.error(
            f"Could not load model artifacts: {exc}. "
            "Run `python train.py` before starting the API."
        )
        # Don't crash — let /health report the issue instead

    yield
    logger.info("API shutting down")


# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────

app = FastAPI(
    title="🌾 Crop Yield Prediction API",
    description=(
        "Production-ready REST API for AI-based crop yield prediction.\n\n"
        "**Model**: XGBoost + LightGBM Stacking Ensemble with Ridge meta-regressor.\n"
        "**Features**: GDD, NDVI proxy, time-series lag features, and more.\n\n"
        "Run `python train.py` to train the model before using `/predict`."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],     # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Helper: build feature row from request
# ─────────────────────────────────────────────

def _build_feature_row(req: PredictionRequest) -> pd.DataFrame:
    """
    Convert an API request into a single-row DataFrame that mirrors
    the training schema (minus lags — filled with 0 for single-row inference).

    In a real system, lags would be fetched from a database of historical
    monthly records. Here we set them to 0 (neutral) and note this in the
    API docs.
    """
    # Extract plain string values from Enum fields
    region_val = req.region.value if hasattr(req.region, "value") else req.region
    crop_val = req.crop.value if hasattr(req.crop, "value") else req.crop

    date = pd.Timestamp(req.date)

    base = {
        "date":              date,
        "temperature_max_c": req.temperature_max_c,
        "temperature_min_c": req.temperature_min_c,
        "rainfall_mm":       req.rainfall_mm,
        "humidity_pct":      req.humidity_pct,
        "soil_moisture":     req.soil_moisture,
        "fertilizer_kg_ha":  req.fertilizer_kg_ha,
    }
    df = pd.DataFrame([base])

    # Calendar features (inline, since FeatureEngineer needs multi-row for lags)
    df["month"] = date.month
    df["year"] = date.year
    df["quarter"] = date.quarter
    df["is_kharif_season"] = int(date.month in range(6, 12))

    # GDD
    t_base = 10.0
    df["gdd"] = max(0, ((req.temperature_max_c + req.temperature_min_c) / 2) - t_base)
    df["gdd_cumulative"] = df["gdd"]  # single-point; no history

    # NDVI proxy
    rain_norm = min(1, req.rainfall_mm / 200)
    heat_stress = max(0, min(1, (req.temperature_max_c - 35) / 10))
    humidity_norm = req.humidity_pct / 100.0
    df["ndvi_proxy"] = float(
        np.tanh(rain_norm * 3) * humidity_norm * (1 - 0.5 * heat_stress)
    )

    # Lag/rolling features set to 0 (no history available in single-row call)
    lag_cols_needed = [
        "rainfall_mm", "temperature_max_c", "humidity_pct"
    ]
    lag_periods = [1, 3, 6]
    windows = [3, 6]
    for col in lag_cols_needed:
        for lag in lag_periods:
            df[f"{col}_lag_{lag}"] = 0.0
        for w in windows:
            df[f"{col}_rolling_mean_{w}"] = df[col]
            df[f"{col}_rolling_std_{w}"] = 0.0

    # One-hot encode region / crop to match training schema
    all_regions = ["Punjab", "Haryana", "UP", "Maharashtra", "Karnataka"]
    all_crops = ["Wheat", "Rice", "Maize", "Soybean"]
    for r in all_regions:
        df[f"region_{r}"] = int(region_val == r)
    for c in all_crops:
        df[f"crop_{c}"] = int(crop_val == c)

    # Drop raw date column
    df = df.drop(columns=["date"])

    return df


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Liveness probe — returns 200 OK with model load status."""
    return HealthResponse(status="ok", model_loaded=_model is not None and _model.model is not None)


@app.get("/features", tags=["Model Info"])
async def list_features() -> dict[str, Any]:
    """Return the list of features the model was trained on."""
    if _model is None or not _model.feature_names_:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run training first.",
        )
    return {"feature_count": len(_model.feature_names_), "features": _model.feature_names_}


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Prediction"],
    summary="Predict crop yield for given agronomic inputs",
)
async def predict(request: PredictionRequest) -> PredictionResponse:
    """
    **Predict crop yield (tonnes/hectare)** given monthly agronomic inputs.

    ### Notes
    - Lag features (e.g., rainfall last month) are set to 0 when called
      without historical context. For better accuracy, provide a batch of
      consecutive monthly rows via a batch endpoint.
    - The model was trained on monthly data. Use month-start dates.
    """
    if _model is None or _model.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please run `python train.py` first.",
        )

    try:
        region_str = request.region.value if hasattr(request.region, "value") else request.region
        crop_str = request.crop.value if hasattr(request.crop, "value") else request.crop
        logger.info(f"Prediction request: region={region_str}, crop={crop_str}, date={request.date}")

        # Build feature row
        feature_df = _build_feature_row(request)

        # Scale numeric columns
        scale_cols = [c for c in NUMERIC_FEATURES if c in feature_df.columns]
        _processor.numeric_features = scale_cols
        feature_df_scaled = _processor.transform(feature_df)

        # Align to model's training feature schema
        model_features = _model.feature_names_
        for col in model_features:
            if col not in feature_df_scaled.columns:
                feature_df_scaled[col] = 0.0
        feature_df_aligned = feature_df_scaled[model_features]

        # Inference
        raw_prediction = _model.model.predict(feature_df_aligned.values)
        predicted_yield = float(max(0.0, raw_prediction[0]))

        logger.info(f"Prediction: {predicted_yield:.4f} t/ha")

        return PredictionResponse(
            predicted_yield_tonnes_per_ha=round(predicted_yield, 4),
            region=region_str,
            crop=crop_str,
            date=request.date,
            top_features=None,   # SHAP is expensive; use a separate /explain endpoint
            model_version="1.0.0",
        )

    except ValueError as exc:
        logger.warning(f"Validation error during prediction: {exc}")
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        logger.exception(f"Unexpected error during prediction: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error. Please check logs.",
        )
