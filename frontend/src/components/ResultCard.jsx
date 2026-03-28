import React from 'react';
import { Target, AlertCircle, Sprout, ShieldCheck, Zap, IndianRupee, Weight } from 'lucide-react';

const ResultCard = ({ prediction, error }) => {
  if (error) {
    return (
      <div className="glass-panel" style={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
        <div className="error-text">
          <AlertCircle size={48} style={{ margin: '0 auto 1rem' }} />
          <h3>Prediction Failed</h3>
          <p>{error}</p>
        </div>
      </div>
    );
  }

  if (!prediction) {
    return (
      <div className="glass-panel" style={{ height: '100%' }}>
        <div className="empty-state">
          <Target className="icon" />
          <p>Awaiting inputs for yield estimation...</p>
        </div>
      </div>
    );
  }

  const {
    predicted_yield_tonnes_per_ha,
    total_yield_tonnes,
    estimated_earnings_inr,
    confidence_interval_lower,
    confidence_interval_upper,
    season_suitability,
    fertilizer_recommendation,
    best_alternative_crop,
    best_alternative_earnings_inr,
    revenue_difference_inr
  } = prediction;

  // Determine badge styling based on suitability
  let badgeClass = "suitability-badge ";
  if (season_suitability.includes("✅")) badgeClass += "success";
  else if (season_suitability.includes("⚠️")) badgeClass += "warning";
  else if (season_suitability.includes("🛑")) badgeClass += "danger";

  return (
    <div className="glass-panel" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div className="result-header">
        <IndianRupee size={20} className="icon" style={{color: '#10b981'}} />
        Estimated Farm Revenue (MSP)
      </div>
      
      <div className="yield-value" style={{color: '#10b981'}}>
        {new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(estimated_earnings_inr)}
      </div>
      
      <div className="confidence-interval" style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', marginTop: '1rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#fff', fontSize: '1rem' }}>
          <Weight size={18} className="icon" /> 
          <strong>Total Volume:</strong> {total_yield_tonnes?.toFixed(2)} tonnes
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <Target size={18} className="icon" />
          <strong>Yield Rate:</strong> {predicted_yield_tonnes_per_ha?.toFixed(2)} t/ha
        </div>
        <div style={{ fontSize: '0.8rem', opacity: 0.7 }}>
          (95% Confidence limit: {confidence_interval_lower?.toFixed(2)} - {confidence_interval_upper?.toFixed(2)} t/ha)
        </div>
      </div>

      <div style={{ flexGrow: 1 }}></div>

      {fertilizer_recommendation && (
        <div className="expert-insight">
          <h4><Sprout size={16}/> Fertilizer Prescription</h4>
          <div className="insight-text">
            {fertilizer_recommendation}
          </div>
        </div>
      )}

      {season_suitability && (
        <div className="expert-insight" style={{ marginTop: '1rem' }}>
          <h4><ShieldCheck size={16}/> Seasonal Suitability Check</h4>
          <div className={`insight-text ${badgeClass}`}>
            {season_suitability}
          </div>
        </div>
      )}

      {best_alternative_crop && (
        <div className="expert-insight" style={{ 
            marginTop: '1.5rem', 
            border: '2px solid var(--primary-color)',
            background: 'linear-gradient(145deg, rgba(14, 165, 233, 0.1) 0%, rgba(15, 23, 42, 0.9) 100%)',
            boxShadow: '0 0 15px rgba(14, 165, 233, 0.2)'
         }}>
          <h4 style={{ color: 'var(--primary-color)', fontSize: '1rem', fontWeight: 'bold' }}>
            <Zap size={18} style={{fill: 'var(--primary-color)'}} /> AI Profit Optimizer
          </h4>
          <div className="insight-text" style={{ fontSize: '1rem', color: '#fff', marginTop: '0.5rem' }}>
            
            {revenue_difference_inr === 0 ? (
               <div style={{ color: 'var(--success-color)', fontWeight: 'bold', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                 ✅ Excellent choice! {prediction.crop} is already the most profitable crop for this land.
               </div>
            ) : (
               <div>
                 Opting for <strong>{best_alternative_crop}</strong> instead of {prediction.crop} could drastically alter your revenue:
                 <div style={{ marginTop: '0.75rem', display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
                   
                   <div style={{ flex: '1', minWidth: '150px', padding: '0.75rem', background: 'rgba(16, 185, 129, 0.1)', border: '1px solid var(--success-color)', borderRadius: '8px' }}>
                     <span style={{ color: 'var(--success-color)', fontWeight: 'bold', fontSize: '0.9rem' }}>+ Potential Profit Increase:</span><br/>
                     <span style={{ color: 'var(--success-color)', fontSize: '1.2rem', fontWeight: 'bold' }}>
                       +{new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(revenue_difference_inr)}
                     </span>
                   </div>

                 </div>
                 <div style={{ marginTop: '0.75rem', fontSize: '0.9rem', opacity: 0.8 }}>
                    Total expected <strong>{best_alternative_crop}</strong> revenue: {new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(best_alternative_earnings_inr)}
                 </div>
               </div>
            )}

          </div>
        </div>
      )}
      
      <div style={{ 
        marginTop: '2rem', 
        fontSize: '0.75rem', 
        color: 'var(--text-muted)',
        textAlign: 'center',
        paddingTop: '1rem',
        borderTop: '1px solid var(--panel-border)'
       }}>
         <Zap size={12} style={{ display: 'inline', marginRight: '4px', verticalAlign: 'middle' }}/>
         Powered by Atomic ML Engine v2.0
      </div>

    </div>
  );
};

export default ResultCard;
