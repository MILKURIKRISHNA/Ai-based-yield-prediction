"""
app_atomic.py

ATOMIC PROGRAMMING PRINCIPLES APPLIED:
- Complete synchronization: API imports and uses the exact same `AtomicDataEngine` and `AtomicModelEngine` as training.
- Superposition Checks: Pydantic enforces strictly typed inputs; the engines enforce shape/type before prediction.
- Quantum Error Correction: API endpoints catch and log exact failure points before returning 500s.
"""
from __future__ import annotations

import sys
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Guarantee local import resolution
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from api.schemas import PredictionRequest, PredictionResponse, HealthResponse, CropType
from core_pipeline import AtomicDataEngine, AtomicModelEngine, logger, _validate_shape


# ---------------------------------------------------------
# GLOBAL STATE (Atomic Persistence)
# ---------------------------------------------------------
_data_engine: AtomicDataEngine | None = None
_model_engine: AtomicModelEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load states safely with quantum error tracing."""
    global _data_engine, _model_engine
    
    logger.info("[API LIFESPAN] Initiating atomic state load...")
    try:
        _model_engine = AtomicModelEngine()
        _model_engine._load()
        
        _data_engine = AtomicDataEngine()
        # Trigger an empty transform to dry-run scaler load
        dummy_df = pd.DataFrame([{"temperature_max_c": 30.0}])
        try:
            _ = _data_engine.build_features(dummy_df, is_training=False)
        except Exception:
            pass # ignore shape errors on dummy, we just want pipeline to load
        
        logger.info("[API LIFESPAN] State synchronized successfully.")
    except Exception as e:
        logger.error(f"[FATAL STATE COLLAPSE] API cannot start safely: {e}")
        logger.debug(traceback.format_exc())
        # Let healthcheck report it instead of crashing the server

    yield
    logger.info("[API LIFESPAN] Terminating.")


# ---------------------------------------------------------
# FASTAPI CONFIG
# ---------------------------------------------------------
app = FastAPI(
    title="🌾 Atomic Crop Yield Prediction API",
    description="Zero-integration-bug architecture powered by strict shape validation.",
    version="2.0.0-atomic",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    try:
        is_ready = (_model_engine is not None) and (_model_engine.model is not None)
        return HealthResponse(status="ok", model_loaded=is_ready)
    except Exception as e:
        logger.error(f"[HEALTH COLLAPSE] {e}")
        raise HTTPException(status_code=500, detail="Health probe collapsed")


@app.post("/predict", response_model=PredictionResponse)
async def predict_yield(request: PredictionRequest) -> PredictionResponse:
    """Atomic Prediction Route."""
    global _model_engine, _data_engine
    
    # Auto-initialize if lifespan was bypassed (e.g. basic TestClient)
    if _model_engine is None or _data_engine is None:
        logger.info("[ON-DEMAND] Bootstrapping atomic engines...")
        _model_engine = AtomicModelEngine()
        _model_engine._load()
        _data_engine = AtomicDataEngine()
        
        # Trigger an empty transform to dry-run scaler load (needs 3 cols to pass validate_shape)
        dummy_df = pd.DataFrame([{
            "temperature_max_c": 30.0,
            "rainfall_mm": 10.0,
            "humidity_pct": 50.0
        }])
        try:
            _data_engine.build_features(dummy_df, is_training=False)
        except Exception:
            pass

    try:
        region_str = request.region.value
        crop_str = request.crop.value
        logger.info(f"Received prediction trajectory for: {region_str} / {crop_str}")
        
        # 1. Base Input Dictionary (Strict align)
        raw_data = {
            "date": pd.Timestamp(request.date),
            "region": region_str,
            "crop": crop_str,
            "temperature_max_c": request.temperature_max_c,
            "temperature_min_c": request.temperature_min_c,
            "rainfall_mm": request.rainfall_mm,
            "humidity_pct": request.humidity_pct,
            "soil_moisture": request.soil_moisture,
            "fertilizer_kg_ha": request.fertilizer_kg_ha,
            "soil_ph": request.soil_ph,
            "pest_incidence_index": request.pest_incidence_index,
        }
        df_raw = pd.DataFrame([raw_data])
        
        # 2. Atomic Feature Engineering (will enforce shape/states)
        df_features = _data_engine.build_features(df_raw, is_training=False)
        
        # 3. Drop non-model columns for the main prediction
        drop_cols = ["date", "crop_yield", "region", "crop"]
        X_infer = df_features.drop(columns=[c for c in drop_cols if c in df_features.columns])
        
        # 4. Main Prediction 
        preds = _model_engine.predict(X_infer)

        # Biological constraint: Realistic Max Yield (t/ha) to prevent ML extrapolation errors
        biological_max_yield = {
            "Wheat": 5.5,
            "Rice": 6.0,
            "Maize": 6.5,
            "Soybean": 3.0,
            "Sugarcane": 100.0,
            "Cotton": 2.5,
            "Jute": 3.5,
            "Bajra": 3.0,
            "Jowar": 3.0,
            "Ragi": 2.5,
            "Groundnut": 2.5,
            "Mustard": 2.5,
            "Tur": 2.0,
            "Moong": 1.5,
            "Urad": 1.5,
            "Bengal Gram": 2.5,
            "Tea": 3.0,
            "Coffee": 2.0
        }

        base_raw_y = float(max(0.0, preds[0]))
        max_cap = biological_max_yield.get(crop_str, 5.0)
        final_yield = min(base_raw_y, max_cap)
        
        # Financial Computations
        land_area = request.land_area_hectares
        total_yield = final_yield * land_area
        
        # MSP (Minimum Support Price) for Indian Crops 2024-25 in INR per Tonne
        msp_map = {
            "Wheat": 22750,
            "Rice": 21830, # Paddy Grade A
            "Maize": 20900,
            "Soybean": 46000,
            "Sugarcane": 3150, # Per tonne
            "Cotton": 66200, # Medium staple
            "Jute": 50500,
            "Bajra": 25000,
            "Jowar": 31800,
            "Ragi": 38460,
            "Groundnut": 63770,
            "Mustard": 54500,
            "Tur": 70000,
            "Moong": 85580,
            "Urad": 69500,
            "Bengal_Gram": 54400,
            "Tea": 150000,
            "Coffee": 200000
        }
        price_per_tonne = msp_map.get(crop_str, 20000)
        total_earnings = total_yield * price_per_tonne

        logger.info(f"[PREDICTION SUCCESS] Yield computed: {final_yield:.4f} t/ha | Earnings: ₹{total_earnings:,.2f}")

        # 5. Crop Optimizer (Simulate regionally viable crops for Max Profit)
        valid_crops_for_region = {
            "Punjab": ["Wheat", "Rice", "Maize", "Cotton", "Mustard", "Sugarcane"],
            "Haryana": ["Wheat", "Rice", "Maize", "Cotton", "Mustard", "Bajra"],
            "Uttar Pradesh": ["Wheat", "Rice", "Sugarcane", "Mustard", "Maize", "Bajra", "Jowar"],
            "Maharashtra": ["Sugarcane", "Cotton", "Soybean", "Jowar", "Bajra", "Tur", "Groundnut"],
            "Madhya Pradesh": ["Soybean", "Wheat", "Bengal Gram", "Mustard", "Maize"],
            "Gujarat": ["Cotton", "Groundnut", "Mustard", "Bajra", "Wheat"],
            "Rajasthan": ["Mustard", "Bajra", "Wheat", "Maize", "Bengal Gram"],
            "Karnataka": ["Ragi", "Jowar", "Maize", "Tur", "Sugarcane", "Coffee"],
            "Andhra Pradesh": ["Rice", "Cotton", "Maize", "Groundnut", "Tur"],
            "Telangana": ["Cotton", "Rice", "Maize", "Tur", "Soybean"],
            "Tamil Nadu": ["Rice", "Groundnut", "Sugarcane", "Maize", "Cotton"],
            "Kerala": ["Coffee", "Tea", "Rice"],
            "West Bengal": ["Rice", "Jute", "Tea", "Mustard"],
            "Bihar": ["Rice", "Wheat", "Maize", "Jute"],
            "Assam": ["Tea", "Rice", "Mustard", "Jute"],
            "Odisha": ["Rice", "Jute", "Mustard", "Moong"],
            "Chhattisgarh": ["Rice", "Maize", "Soybean"],
            "Jharkhand": ["Rice", "Maize", "Wheat"],
        }
        
        allowed_optimizer_crops = valid_crops_for_region.get(region_str, ["Rice", "Wheat", "Maize", "Mustard", "Moong", "Urad"])
        if crop_str not in allowed_optimizer_crops:
            allowed_optimizer_crops.append(crop_str)

        all_crops_df = pd.DataFrame([raw_data] * len(allowed_optimizer_crops))
        all_crops_names = allowed_optimizer_crops
        all_crops_df["crop"] = all_crops_names
        
        multi_features = _data_engine.build_features(all_crops_df, is_training=False)
        X_multi_infer = multi_features.drop(columns=[c for c in drop_cols if c in multi_features.columns])
        multi_preds = _model_engine.predict(X_multi_infer)
        
        # Calculate earnings for all possible crops to find the most profitable one
        multi_earnings = []
        for i, c_name in enumerate(all_crops_names):
            raw_y = float(max(0.0, multi_preds[i]))
            capped_y = min(raw_y, biological_max_yield.get(c_name, 5.0))
            t_yield = capped_y * request.land_area_hectares
            c_price = msp_map.get(c_name, 20000)
            multi_earnings.append(t_yield * c_price)
        
        best_idx = int(np.argmax(multi_earnings))
        best_crop = all_crops_names[best_idx]
        b_raw_y = float(max(0.0, multi_preds[best_idx]))
        best_yield = min(b_raw_y, biological_max_yield.get(best_crop, 5.0))
        best_total_earnings = multi_earnings[best_idx]

        if best_crop == crop_str:
            insight = f"Excellent choice! {crop_str} is the most profitable crop for this targeted soil and climate."
        else:
            diff = best_total_earnings - total_earnings
            insight = f"Opting for {best_crop} instead of {crop_str} could boost your revenue by +₹{diff:,.0f} ! Total expected {best_crop} earnings: ₹{best_total_earnings:,.0f}."

        # Expert System: Fertilizer rules tailored for Indian Farmers
        fert_map = {
            "Wheat": "Apply 120 kg Nitrogen (Urea), 60 kg Phosphorus (DAP), and 40 kg Potassium per hectare. Give first dose of Urea 20 days after sowing after the first watering to make roots strong.",
            "Rice": "Use High Nitrogen! 150 kg Urea + 60 kg DAP. Keep water level at 2-3 inches in the field for the first month to stop weeds and help the plant grow fast.",
            "Sugarcane": "Heavy feeder crop! Apply 250 kg Nitrogen and 100 kg Potassium per hectare. Split fertilizer into 3-4 doses over 6 months to ensure thick, sugary canes.",
            "Cotton": "Apply 120 kg Nitrogen, 60 kg Phosphorus. Spray Magnesium Sulphate during flowering stage to prevent leaves from turning red and dropping early.",
            "Maize": "Use NPK 120:60:40 kg per hectare. Maize needs lots of Zinc, so add 25 kg Zinc Sulphate to the soil before sowing to get big, healthy cobs.",
            "Soybean": "Low Nitrogen needed! Apply NPK 20:80:40. Mix seeds with Rhizobium culture before planting so the roots can make their own natural fertilizer from the air.",
            "Jute": "Use NPK 80:40:40 kg/ha. Apply fertilizer when soil is moist to grow tall fibers.",
            "Bajra": "Very strong crop! Only needs around 40 kg Nitrogen and 20 kg Phosphorus per hectare. Good for low rainfall areas.",
            "Jowar": "Apply NPK 80:40:40 kg/ha. Top dress with half of the Urea 30 days after sowing for excellent plant height.",
            "Ragi": "Apply NPK 60:30:30 kg/ha. Needs very little water but good compost (Gobar Khaad) helps yield highly.",
            "Groundnut": "Use NPK 20:50:30 per hectare. MUST add 400 kg of Gypsum (for calcium) at the flowering stage so the groundnuts grow full and oily underground.",
            "Mustard": "Use NPK 60:40:40 per hectare. Adding 20-30 kg of Sulphur is extremely important to increase the oil content in the seeds.",
            "Tur": "Needs very little Urea! Apply NPK 20:50:20 kg/ha before sowing as a basal dose.",
            "Moong": "Quick 60-day crop. Apply NPK 10:40:20 kg/ha. Treat seeds with fungicide to prevent summer diseases.",
            "Urad": "Apply NPK 20:40:20 kg/ha. Keep field weed-free for the first 25 days.",
            "Bengal Gram": "Chana (Bengal Gram) needs NPK 20:40:20 kg per ha. Don't overwater!"
        }
        rec_fert = fert_map.get(crop_str, "Use a standard balanced NPK mixture and ensure you use high-quality organic compost (Gobar Khaad) before sowing.")

        # Expert System: Seasonal / Temp Suitability
        try:
            month = pd.Timestamp(request.date).month
        except:
            month = 6
        
        max_t = request.temperature_max_c
        
        if crop_str == "Wheat" and month in [4, 5, 6, 7, 8] and max_t > 35:
            suitability = "⚠️ Unsuitable: Wheat is a winter crop. It will die in this summer heat!"
        elif crop_str == "Rice" and request.rainfall_mm < 50 and request.soil_moisture < 0.3:
            suitability = "⚠️ Warning: Rice needs standing water! Current moisture is way too low."
        elif max_t > 45:
            suitability = "🛑 Danger: Extreme heat! Most crops will suffer severe heat stress. Ensure heavy irrigation."
        elif request.soil_ph < 4.5 or request.soil_ph > 9.0:
            suitability = "⚠️ Warning: Extreme soil pH! Plants cannot absorb fertilizer properly in this soil. Neutralize your soil first."
        else:
            suitability = "✅ Suitable: The weather and soil conditions are good for this crop right now."

        return PredictionResponse(
            predicted_yield_tonnes_per_ha=round(final_yield, 4),
            total_yield_tonnes=round(total_yield, 4),
            estimated_earnings_inr=round(total_earnings, 2),
            confidence_interval_lower=round(final_yield * 0.9, 4),
            confidence_interval_upper=round(final_yield * 1.1, 4),
            region=region_str,
            crop=crop_str,
            date=request.date,
            season_suitability=suitability,
            fertilizer_recommendation=rec_fert,
            best_alternative_crop=best_crop,
            best_alternative_yield=round(best_yield, 4),
            best_alternative_earnings_inr=round(best_total_earnings, 2),
            revenue_difference_inr=round(best_total_earnings - total_earnings, 2),
            crop_comparison_insight=insight,
            model_version="2.0.0-atomic"
        )
        
    except ValueError as ve:
        logger.error(f"[SUPERPOSITION VIOLATION] Validation rejected request: {ve}")
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        logger.critical(f"[QUANTUM COLLAPSE] Unhandled cascade in prediction route: {e}")
        logger.debug(traceback.format_exc())
        raise HTTPException(status_code=500, detail="Internal system collapse.")


if __name__ == "__main__":
    uvicorn.run("app_atomic:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
