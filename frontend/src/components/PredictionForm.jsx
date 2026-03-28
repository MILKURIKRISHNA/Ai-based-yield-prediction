import React, { useState } from 'react';
import { Leaf, MapPin, Calendar, Thermometer, CloudRain, Droplets, Sprout, Loader2, Bug, FlaskConical } from 'lucide-react';

const REGIONS = [
  "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", 
  "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka", 
  "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram", 
  "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", 
  "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal", 
  "Andaman and Nicobar", "Chandigarh", "Dadra and Nagar Haveli", "Delhi", 
  "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry"
];

const CROPS = [
  "Wheat", "Rice", "Maize", "Soybean", "Sugarcane", "Cotton", "Jute", 
  "Bajra", "Jowar", "Ragi", "Groundnut", "Mustard", "Tur", "Moong", 
  "Urad", "Bengal Gram", "Tea", "Coffee"
];

const PredictionForm = ({ onSubmit, isLoading }) => {
  const [formData, setFormData] = useState({
    region: 'Punjab',
    crop: 'Wheat',
    date: '2024-06-01',
    land_area_hectares: 5.0,
    temperature_max_c: 32.5,
    temperature_min_c: 20.1,
    rainfall_mm: 85.0,
    humidity_pct: 72.0,
    soil_moisture: 0.45,
    fertilizer_kg_ha: 150.0,
    soil_ph: 6.5,
    pest_incidence_index: 0.1
  });

  const handleChange = (e) => {
    const { name, value, type } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: type === 'number' ? parseFloat(value) : value
    }));
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    onSubmit(formData);
  };

  return (
    <div className="glass-panel">
      <h2 style={{ marginBottom: '1.5rem', fontSize: '1.5rem', fontWeight: '600' }}>Agronomic Inputs</h2>
      <form onSubmit={handleSubmit} className="form-grid">
        
        <div className="input-group">
          <label><MapPin className="icon" /> Region</label>
          <select name="region" value={formData.region} onChange={handleChange} className="glass-input">
            {REGIONS.map(r => <option key={r} value={r}>{r}</option>)}
          </select>
        </div>

        <div className="input-group">
          <label><Leaf className="icon" /> Crop Type</label>
          <select name="crop" value={formData.crop} onChange={handleChange} className="glass-input">
            {CROPS.map(c => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>

        <div className="input-group" style={{ gridColumn: '1 / -1' }}>
          <label><MapPin className="icon" style={{color: 'var(--success-color)'}}/> Land Area (Hectares)</label>
          <input type="number" name="land_area_hectares" value={formData.land_area_hectares} onChange={handleChange} className="glass-input" step="0.1" min="0.1" required />
        </div>

        <div className="input-group">
          <label><Calendar className="icon" /> Sowing Date (YYYY-MM-DD)</label>
          <input type="date" name="date" value={formData.date} onChange={handleChange} className="glass-input" required />
        </div>

        <div className="input-group">
          <label><Thermometer className="icon" /> Maximum Temperature (°C)</label>
          <input type="number" name="temperature_max_c" value={formData.temperature_max_c} onChange={handleChange} className="glass-input" step="0.1" required />
        </div>

        <div className="input-group">
          <label><Thermometer className="icon" /> Minimum Temperature (°C)</label>
          <input type="number" name="temperature_min_c" value={formData.temperature_min_c} onChange={handleChange} className="glass-input" step="0.1" required />
        </div>

        <div className="input-group">
          <label><CloudRain className="icon" /> Expected Rainfall (mm)</label>
          <input type="number" name="rainfall_mm" value={formData.rainfall_mm} onChange={handleChange} className="glass-input" step="0.1" required />
        </div>

        <div className="input-group">
          <label><Droplets className="icon" /> Relative Humidity (%)</label>
          <input type="number" name="humidity_pct" value={formData.humidity_pct} onChange={handleChange} className="glass-input" step="0.1" required />
        </div>

        <div className="input-group">
          <label><Droplets className="icon" /> Soil Moisture Index (0-1)</label>
          <input type="number" name="soil_moisture" value={formData.soil_moisture} onChange={handleChange} className="glass-input" step="0.01" min="0" max="1" required />
        </div>

        <div className="input-group">
          <label><FlaskConical className="icon" /> Soil pH Level (0-14)</label>
          <input type="number" name="soil_ph" value={formData.soil_ph} onChange={handleChange} className="glass-input" step="0.1" min="0" max="14" required />
        </div>

        <div className="input-group">
          <label><Sprout className="icon" /> Total Fertilizer Applied (kg/ha)</label>
          <input type="number" name="fertilizer_kg_ha" value={formData.fertilizer_kg_ha} onChange={handleChange} className="glass-input" step="0.1" required />
        </div>

        <div className="input-group" style={{ gridColumn: '1 / -1' }}>
          <label><Bug className="icon" /> Pest Incidence Index (0-1)</label>
          <input type="range" name="pest_incidence_index" style={{accentColor: 'var(--primary-color)'}} value={formData.pest_incidence_index} onChange={handleChange} className="glass-input" step="0.01" min="0" max="1" required />
          <div style={{ textAlign: 'right', fontSize: '0.8rem', marginTop: '-0.2rem' }}>Value: {formData.pest_incidence_index}</div>
        </div>

        <div style={{ gridColumn: '1 / -1' }}>
          <button type="submit" className="btn-primary" disabled={isLoading}>
            {isLoading ? (
              <><Loader2 className="spinner" /> Analyzing Inputs...</>
            ) : (
              'Predict Yield'
            )}
          </button>
        </div>

      </form>
    </div>
  );
};

export default PredictionForm;
