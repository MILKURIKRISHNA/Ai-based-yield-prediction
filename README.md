# Crop Yield Prediction System

> **Production-ready AI system for predicting crop yields using an Ensemble Stacking ML model, deployed via FastAPI.**

---

## 🏗️ Project Structure

```
ai-based yield prediction/
├── app.py                   # 🚀 Top-level entry point (python app.py)
├── train.py                 # End-to-end training pipeline (CLI)
├── data_processor.py        # DataProcessor — cleaning & scaling
├── feature_engineer.py      # FeatureEngineer — GDD, NDVI proxy, lag features
├── yield_model.py           # YieldModel — XGBoost + LightGBM stacking with Ridge meta
├── explainability.py        # Explainability — SHAP Explainer + summary/bar plots
├── requirements.txt
├── api/
│   ├── main.py              # FastAPI application (all endpoints)
│   └── schemas.py           # Pydantic schemas with enum & cross-field validation
├── data/
│   └── generate_sample_data.py   # Synthetic dataset generator
├── utils/
│   └── logger.py            # Centralized logging
├── artifacts/               # Saved model & scaler (auto-created after training)
│   └── plots/               # SHAP explanation PNGs
└── logs/                    # Log files (auto-created)
```

---

## ⚙️ Setup

```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start — Full Pipeline

### Step 1: Train the Model

```bash
python train.py
```

This will:
- Auto-generate synthetic training data if `data/crop_yield_data.csv` doesn't exist
- Run **5-fold TimeSeriesSplit** cross-validation
- Save trained model → `artifacts/yield_model.pkl`
- Save scaler → `artifacts/scaler.pkl`
- Generate **SHAP explanation plots** → `artifacts/plots/`

Optional flags:
```bash
python train.py --data data/crop_yield_data.csv --test-size 0.2 --no-shap
```

### Step 2: Start the API

```bash
# Development (hot-reload)
python app.py

# OR via uvicorn directly
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# Production (multi-process)
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 4
```

API: **http://localhost:8000** | Swagger UI: **http://localhost:8000/docs**

### Step 3: Call the Predict Endpoint

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "region": "Punjab",
    "crop": "Wheat",
    "date": "2024-06-01",
    "temperature_max_c": 32.5,
    "temperature_min_c": 20.1,
    "rainfall_mm": 85.0,
    "humidity_pct": 72.0,
    "soil_moisture": 0.45,
    "fertilizer_kg_ha": 150.0
  }'
```

**Response:**
```json
{
  "predicted_yield_tonnes_per_ha": 3.1842,
  "region": "Punjab",
  "crop": "Wheat",
  "date": "2024-06-01",
  "top_features": null,
  "model_version": "1.0.0"
}
```

---

## 📡 API Endpoints

| Method | Endpoint   | Description                                   |
|--------|------------|-----------------------------------------------|
| `GET`  | `/health`  | Liveness probe — checks if model is loaded    |
| `GET`  | `/features`| Lists all model input features                |
| `POST` | `/predict` | Predicts crop yield (tonnes/hectare)          |
| `GET`  | `/docs`    | Interactive Swagger UI                        |
| `GET`  | `/redoc`   | ReDoc API documentation                       |

---

## 🧠 ML Architecture

| Component        | Choice                   | Rationale                                      |
|-----------------|--------------------------|------------------------------------------------|
| Base Learner 1  | XGBoost                  | High accuracy, handles missing values          |
| Base Learner 2  | LightGBM                 | Fast training, excellent on tabular data       |
| Meta Learner    | Ridge Regression         | Stable, low-variance ensemble combination      |
| Cross-Validation| TimeSeriesSplit          | Prevents data leakage from future to past      |
| Explainability  | `shap.Explainer` + Tree  | Universal API with TreeExplainer fallback      |

### Key Features Engineered

- **Growing Degree Days (GDD)**: `GDD = max(0, (T_max + T_min)/2 - T_base)`  
  Tracks cumulative heat for crop phenological development.
- **NDVI Proxy**: Simulated vegetation greenness from rainfall, temperature & humidity.
- **Lag Features**: `rainfall_lag_1`, `rainfall_lag_3`, etc. — captures carryover soil moisture effects.
- **Rolling Statistics**: 3 and 6-month rolling mean and std for trend detection.

---

## 🔍 Data Validation (Pydantic)

`api/schemas.py` enforces validation at the API boundary:

| Validation Rule                   | Field(s)                             |
|-----------------------------------|--------------------------------------|
| Enum constraint                   | `region` (Punjab/Haryana/UP/…)       |
| Enum constraint                   | `crop` (Wheat/Rice/Maize/Soybean)    |
| ISO date format (YYYY-MM-DD)      | `date`                               |
| Numeric range checks              | All temperature, rainfall, humidity  |
| Cross-field: min < max temp       | `temperature_min_c`, `temperature_max_c` |

---

## 📊 SHAP Explainability

After training, find explanation plots in `artifacts/plots/`:

| File                      | Description                                          |
|---------------------------|------------------------------------------------------|
| `shap_summary_plot.png`   | Beeswarm plot — importance + direction per feature   |
| `shap_bar_importance.png` | Global mean |SHAP| bar chart for presentations       |

The `Explainability` module uses **`shap.Explainer`** (the modern universal API), which auto-selects `TreeExplainer` for XGBoost/LightGBM internally. A direct `TreeExplainer` fallback is used if needed.

---

## 📝 Logging

All logs are written to `logs/pipeline.log` (training) and `logs/api.log` (API).

Format: `timestamp | LEVEL | module | message`

---

## 🔒 Production Notes

- Tighten `allow_origins` in `api/main.py` for production deployments
- Store model artifacts in cloud storage (S3/GCS) for multi-instance deployments
- Add auth middleware (API keys / JWT) before public exposure
- Use `--workers 4` with uvicorn (or Gunicorn) for multi-process serving
- Set `reload=False` in production — only `True` for development
