"""
Pydantic schemas for the FastAPI prediction endpoint.

All field-level validation is enforced before the request reaches the handler,
so the model layer can assume clean, in-range inputs.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ─────────────────────────────────────────────
# Enum constraints — must match training data
# ─────────────────────────────────────────────

class Region(str, Enum):
    Andhra_Pradesh = "Andhra Pradesh"
    Arunachal_Pradesh = "Arunachal Pradesh"
    Assam = "Assam"
    Bihar = "Bihar"
    Chhattisgarh = "Chhattisgarh"
    Goa = "Goa"
    Gujarat = "Gujarat"
    Haryana = "Haryana"
    Himachal_Pradesh = "Himachal Pradesh"
    Jharkhand = "Jharkhand"
    Karnataka = "Karnataka"
    Kerala = "Kerala"
    Madhya_Pradesh = "Madhya Pradesh"
    Maharashtra = "Maharashtra"
    Manipur = "Manipur"
    Meghalaya = "Meghalaya"
    Mizoram = "Mizoram"
    Nagaland = "Nagaland"
    Odisha = "Odisha"
    Punjab = "Punjab"
    Rajasthan = "Rajasthan"
    Sikkim = "Sikkim"
    Tamil_Nadu = "Tamil Nadu"
    Telangana = "Telangana"
    Tripura = "Tripura"
    Uttar_Pradesh = "Uttar Pradesh"
    Uttarakhand = "Uttarakhand"
    West_Bengal = "West Bengal"
    Andaman_and_Nicobar = "Andaman and Nicobar"
    Chandigarh = "Chandigarh"
    Dadra_and_Nagar_Haveli = "Dadra and Nagar Haveli"
    Delhi = "Delhi"
    Jammu_and_Kashmir = "Jammu and Kashmir"
    Ladakh = "Ladakh"
    Lakshadweep = "Lakshadweep"
    Puducherry = "Puducherry"


class CropType(str, Enum):
    Wheat = "Wheat"
    Rice = "Rice"
    Maize = "Maize"
    Soybean = "Soybean"
    Sugarcane = "Sugarcane"
    Cotton = "Cotton"
    Jute = "Jute"
    Bajra = "Bajra"
    Jowar = "Jowar"
    Ragi = "Ragi"
    Groundnut = "Groundnut"
    Mustard = "Mustard"
    Tur = "Tur"
    Moong = "Moong"
    Urad = "Urad"
    Bengal_Gram = "Bengal Gram"
    Tea = "Tea"
    Coffee = "Coffee"


# ─────────────────────────────────────────────
# Request schema
# ─────────────────────────────────────────────

_REGION_VALUES = ", ".join(r.value for r in Region)
_CROP_VALUES   = ", ".join(c.value for c in CropType)


class PredictionRequest(BaseModel):
    """
    Input payload for a single crop yield prediction.

    All agronomic measurements are validated against physically realistic
    ranges.  ``region`` and ``crop`` are constrained to the values present
    in the training dataset — unknown values would be silently one-hot
    encoded to all-zeros (no match), degrading accuracy significantly.
    """

    region: Region = Field(
        ...,
        example="Punjab",
        description=f"Geographic region. Must be one of: {_REGION_VALUES}.",
    )
    crop: CropType = Field(
        ...,
        example="Wheat",
        description=f"Crop type. Must be one of: {_CROP_VALUES}.",
    )
    date: str = Field(
        ...,
        example="2024-06-01",
        description="Month for prediction in YYYY-MM-DD format (use month-start dates).",
    )

    # ── Agronomic inputs ─────────────────────────────────────────────
    temperature_max_c: float = Field(
        ..., ge=-10, le=60, example=32.5,
        description="Maximum daily temperature (°C). Range: -10 to 60.",
    )
    temperature_min_c: float = Field(
        ..., ge=-20, le=50, example=20.1,
        description="Minimum daily temperature (°C). Range: -20 to 50.",
    )
    rainfall_mm: float = Field(
        ..., ge=0, le=1000, example=85.0,
        description="Monthly total rainfall (mm). Range: 0 to 1000.",
    )
    humidity_pct: float = Field(
        ..., ge=0, le=100, example=72.0,
        description="Relative humidity (%). Range: 0 to 100.",
    )
    soil_moisture: float = Field(
        ..., ge=0, le=1, example=0.45,
        description="Volumetric soil moisture index [0–1].",
    )
    fertilizer_kg_ha: float = Field(
        ..., ge=0, le=1000, example=150.0,
        description="Fertilizer applied (kg/ha). Range: 0 to 1000.",
    )
    soil_ph: float = Field(
        ..., ge=0, le=14, example=6.5,
        description="Soil pH. Range: 0 to 14.",
    )
    pest_incidence_index: float = Field(
        ..., ge=0, le=1, example=0.15,
        description="Pest incidence severity (0.0 to 1.0).",
    )
    land_area_hectares: float = Field(
        ..., ge=0.1, le=10000, example=5.0,
        description="Farm land area in Hectares to compute total yield & cost.",
    )

    # ── Cross-field validators ────────────────────────────────────────

    @field_validator("date")
    @classmethod
    def validate_date_format(cls, v: str) -> str:
        """Ensure date is parsable as YYYY-MM-DD."""
        import datetime
        try:
            datetime.date.fromisoformat(v)
        except ValueError:
            raise ValueError("date must be in YYYY-MM-DD format (e.g. '2024-06-01')")
        return v

    @model_validator(mode="after")
    def min_less_than_max(self) -> "PredictionRequest":
        """temperature_min_c must be strictly less than temperature_max_c."""
        if self.temperature_min_c >= self.temperature_max_c:
            raise ValueError(
                f"temperature_min_c ({self.temperature_min_c}) must be "
                f"less than temperature_max_c ({self.temperature_max_c})"
            )
        return self


# ─────────────────────────────────────────────
# Response schema
# ─────────────────────────────────────────────

class PredictionResponse(BaseModel):
    """Response payload for a crop yield prediction."""

    predicted_yield_tonnes_per_ha: float = Field(
        ...,
        description="Predicted crop yield in tonnes per hectare.",
        example=3.456,
    )
    total_yield_tonnes: float = Field(
        ...,
        description="Total harvested yield based on land area.",
        example=17.28,
    )
    estimated_earnings_inr: float = Field(
        ...,
        description="Estimated gross earnings based on standard MSP.",
        example=393120.0,
    )
    confidence_interval_lower: float = Field(
        ...,
        description="Lower bound of the 95% confidence interval for the predicted yield.",
        example=3.0,
    )
    region: str
    crop: str
    date: str
    top_features: Optional[list[dict]] = Field(
        default=None,
        description="Top 5 features driving this prediction (from SHAP, if available).",
    )
    season_suitability: Optional[str] = Field(
        default=None,
        description="Agronomic advice on season/climate matches.",
    )
    fertilizer_recommendation: Optional[str] = Field(
        default=None,
        description="Advised fertilizer based on crop type.",
    )
    best_alternative_crop: Optional[str] = Field(
        default=None,
        description="The AI-suggested crop that yields the absolute highest under current conditions.",
    )
    best_alternative_yield: Optional[float] = Field(
        default=None,
        description="The predicted yield of the best alternative crop.",
    )
    best_alternative_earnings_inr: Optional[float] = Field(
        default=None,
        description="The predicted total earnings of the best alternative crop.",
    )
    revenue_difference_inr: Optional[float] = Field(
        default=None,
        description="The difference in revenue between the best crop and chosen crop.",
    )
    crop_comparison_insight: Optional[str] = Field(
        default=None,
        description="A plain language comparison between user's crop and the AI optimal crop.",
    )
    model_version: str = Field(default="2.0.0-atomic")


# ─────────────────────────────────────────────
# Health schema
# ─────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
