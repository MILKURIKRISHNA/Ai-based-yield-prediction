import React, { useState } from 'react';
import PredictionForm from './components/PredictionForm';
import ResultCard from './components/ResultCard';
import { predictYield } from './api';
import { Leaf, Award, ShieldCheck, TrendingUp, Sparkles, Sprout } from 'lucide-react';
import './index.css';

function App() {
  const [prediction, setPrediction] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  const handlePredict = async (formData) => {
    setIsLoading(true);
    setError(null);
    try {
      const result = await predictYield(formData);
      setPrediction(result);
      
      // Scroll to result slightly delayed for smooth effect
      setTimeout(() => {
        document.getElementById('result-section')?.scrollIntoView({ behavior: 'smooth' });
      }, 300);
    } catch (err) {
      setError(err.message || 'Failed to communicate with the AI engine.');
      console.error(err);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app-container">
      {/* PROFESSIONAL HEADER */}
      <header className="app-header glass-panel">
        <div className="brand">
          <Leaf className="brand-logo" />
          <span className="brand-name">AgriForecast</span>
        </div>
        <nav className="header-nav">
          <a href="#platform">Overview</a>
          <a href="#features">Features</a>
          <a href="#estimator" className="btn-primary-small">Start Tool</a>
        </nav>
      </header>

      {/* HERO SECTION */}
      <section className="hero-section" id="platform">
        <div className="hero-content">
          <h1 className="hero-title">Precision Agriculture,<br/>Powered by Intelligence.</h1>
          <p className="hero-subtitle">
            AgriForecast integrates advanced climate models, soil analytics, and machine learning to deliver sub-field accuracy on crop yields. Navigate weather volatility and optimize resources with military-grade precision. Designed for Indian Farmers to maximize their harvest.
          </p>
          <div className="hero-actions">
            <a href="#estimator" className="btn-primary" style={{ display: 'inline-flex', width: 'auto', marginRight: '1rem', padding: '1rem 2rem' }}>
              Check Your Farm Yield
            </a>
          </div>
        </div>
        <div className="hero-image-wrapper">
           <img 
            src="https://images.unsplash.com/photo-1625246333195-78d9c38ad449?q=80&w=1000&auto=format&fit=crop" 
            alt="Futuristic Smart Farming Data" 
            className="hero-image img-glass"
          />
        </div>
      </section>

      {/* FEATURES ROW */}
      <section className="features-section" id="features">
        <div className="feature-card glass-panel">
          <div className="feature-icon-wrapper"><TrendingUp /></div>
          <h3>Yield Analytics</h3>
          <p>Predict harvest volumes per hectare based on over 80+ dynamic agronomic vectors and historical climate data.</p>
        </div>
        <div className="feature-card glass-panel">
          <div className="feature-icon-wrapper"><Sprout /></div>
          <h3>Fertilizer Intelligence</h3>
          <p>Instantly receive optimal fertilizer NPK mixture recommendations tailored perfectly to your target crop and soil pH.</p>
        </div>
        <div className="feature-card glass-panel">
          <div className="feature-icon-wrapper"><Award /></div>
          <h3>Season Suitability</h3>
          <p>Algorithmic safety checks evaluate the risk of crop-failure against live extreme weather constraints and seasonal timing.</p>
        </div>
      </section>

      {/* ESTIMATOR PLATFORM */}
      <section id="estimator" className="estimator-section">
        <div className="section-header">
          <h2>AI Yield Evaluator</h2>
          <p>Input your localized parameters to run a remote simulation.</p>
        </div>
        
        <div className="dashboard-grid">
          <div className="dashboard-left">
             <PredictionForm onSubmit={handlePredict} isLoading={isLoading} />
          </div>
          
          <div className="dashboard-right" id="result-section">
            <ResultCard prediction={prediction} error={error} />
          </div>
        </div>
      </section>
      
      <footer className="footer">
        <p>© 2026 AgriForecast Inc. Dedicated to empowering Indian Farmers.</p>
      </footer>
    </div>
  );
}

export default App;
