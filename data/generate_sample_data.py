"""
Synthetic data generator for the Crop Yield Prediction System.

Generates a realistic multi-year, multi-crop, multi-region dataset with:
- Seasonal temperature and rainfall patterns
- Realistic crop yield targets (tonnes/hectare)
- Sufficient rows for time-series cross-validation

Usage:
    python data/generate_sample_data.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
NUM_YEARS = 3
REGIONS = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", 
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka", 
    "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram", 
    "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", 
    "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal", 
    "Andaman and Nicobar", "Chandigarh", "Dadra and Nagar Haveli", "Delhi", 
    "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry"
]
CROPS = [
    "Wheat", "Rice", "Maize", "Soybean", "Sugarcane", "Cotton", "Jute", 
    "Bajra", "Jowar", "Ragi", "Groundnut", "Mustard", "Tur", "Moong", 
    "Urad", "Bengal Gram", "Tea", "Coffee"
]
OUTPUT_PATH = Path("data/crop_yield_data.csv")


def generate(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []

    for region in REGIONS:
        # Region-level climate baseline (latitude proxy)
        base_temp = rng.uniform(18, 30)
        base_rain = rng.uniform(40, 120)

        for crop in CROPS:
            for year in range(2010, 2010 + NUM_YEARS):
                for month in range(1, 13):
                    # Seasonal temperature: sine wave peaking in summer
                    seasonal_temp_offset = 8 * np.sin(2 * np.pi * (month - 1) / 12)
                    t_max = base_temp + seasonal_temp_offset + rng.normal(0, 1.5)
                    t_min = t_max - rng.uniform(5, 12)

                    # Rainfall: monsoon peak July-September (months 7-9)
                    monsoon_factor = max(0, np.sin(np.pi * (month - 3) / 7))
                    rainfall_mm = max(0, base_rain * monsoon_factor + rng.normal(0, 15))

                    humidity_pct = min(100, max(20, 40 + 40 * monsoon_factor + rng.normal(0, 5)))
                    soil_moisture = min(1.0, max(0, rainfall_mm / 200 + rng.normal(0, 0.05)))
                    fertilizer_kg_ha = rng.uniform(80, 250)
                    soil_ph = min(14.0, max(0.0, rng.uniform(5.5, 8.5)))
                    # Pest incidence increases heavily with high humidity and temperature
                    pest_incidence_index = min(1.0, max(0.0, (humidity_pct/100) * 0.5 + (max(0, t_max-25)/20) * 0.5 + rng.normal(0, 0.1)))

                    # Yield is a function of temperature, rainfall, and fertilizer, dragged down by pests and extreme pH
                    optimal_temp_yield = max(0, 1 - abs(t_max - 25) / 15)
                    optimal_rain_yield = min(1, rainfall_mm / 80)
                    
                    base_yield_map = {
                        "Wheat": 3.5, "Rice": 4.0, "Maize": 3.0, "Soybean": 2.0,
                        "Sugarcane": 70.0, "Cotton": 0.5, "Jute": 2.5, "Bajra": 1.5,
                        "Jowar": 1.0, "Ragi": 1.7, "Groundnut": 1.5, "Mustard": 1.5,
                        "Tur": 1.0, "Moong": 0.5, "Urad": 0.6, "Bengal Gram": 1.0,
                        "Tea": 2.0, "Coffee": 1.0
                    }
                    base_yield = base_yield_map.get(crop, 2.0)
                    
                    # pH deviation penalty (ideal ~6.5)
                    ph_penalty = 1.0 - min(0.5, abs(soil_ph - 6.5) * 0.1)
                    # pest penalty
                    pest_penalty = 1.0 - (pest_incidence_index * 0.4)

                    crop_yield = (
                        base_yield
                        * (0.5 * optimal_temp_yield + 0.3 * optimal_rain_yield + 0.2 * (fertilizer_kg_ha / 250))
                        * ph_penalty * pest_penalty
                        * rng.uniform(0.85, 1.15)
                    )

                    records.append({
                        "date":              pd.Timestamp(year=year, month=month, day=1),
                        "region":            region,
                        "crop":              crop,
                        "temperature_max_c": round(t_max, 2),
                        "temperature_min_c": round(t_min, 2),
                        "rainfall_mm":       round(rainfall_mm, 2),
                        "humidity_pct":      round(humidity_pct, 2),
                        "soil_moisture":     round(soil_moisture, 4),
                        "fertilizer_kg_ha":  round(fertilizer_kg_ha, 2),
                        "soil_ph":           round(soil_ph, 2),
                        "pest_incidence_index": round(pest_incidence_index, 4),
                        "crop_yield":        round(max(0.01, crop_yield), 4),
                    })

    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    return df


if __name__ == "__main__":
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"✓ Generated {len(df):,} rows → {OUTPUT_PATH}")
    print(df.head(3).to_string(index=False))
