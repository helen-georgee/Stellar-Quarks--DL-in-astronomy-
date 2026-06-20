#!/usr/bin/env python3
"""
Kepler Exoplanet Prediction Script
Loads trained ensemble model and makes predictions on new data
Usage: python kepler_predict.py <features_json> [model_path]
"""

import sys
import json
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
import warnings
warnings.filterwarnings('ignore')

# Disable GPU for prediction (faster startup)
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Fix Windows encoding issues
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

class KeplerPredictor:
    def __init__(self, model_path='python_scripts/models/kepler_improved_ensemble'):
        self.model_path = model_path
        self.nn_model = None
        self.xgb_model = None
        self.lgb_model = None
        self.scaler = None
        self.feature_columns = None
        self.base_feature_columns = None
        self.optimal_threshold = 0.5
        self.ensemble_weights = {'xgb': 0.35, 'lgb': 0.35, 'nn': 0.30}
        self.feature_means = None  # Will store mean values from training
    
    def load_models(self):
        """Load the trained ensemble models and preprocessing objects"""
        try:
            # Load neural network model
            self.nn_model = keras.models.load_model(f'{self.model_path}_nn.h5')
            print(f"[OK] Loaded neural network model", file=sys.stderr)
            
            # Load ensemble components
            ensemble_data = joblib.load(f'{self.model_path}_ensemble.pkl')
            self.xgb_model = ensemble_data['xgb_model']
            self.lgb_model = ensemble_data['lgb_model']
            self.scaler = ensemble_data['scaler']
            self.feature_columns = ensemble_data['feature_columns']
            self.optimal_threshold = ensemble_data['optimal_threshold']
            
            # Calculate feature means from scaler for missing value handling
            # After scaling, mean=0, but we can use scaler's mean_ attribute
            if hasattr(self.scaler, 'mean_'):
                self.feature_means = self.scaler.mean_
            
            # Identify base features (21 original) vs engineered (6 additional)
            engineered_features = ['radius_ratio', 'signal_strength', 'log_insol', 
                                   'log_period', 'snr_per_transit', 'habitability_metric']
            self.base_feature_columns = [f for f in self.feature_columns if f not in engineered_features]
            
            print(f"[OK] Loaded XGBoost model", file=sys.stderr)
            print(f"[OK] Loaded LightGBM model", file=sys.stderr)
            print(f"[OK] Loaded scaler", file=sys.stderr)
            print(f"[OK] Base features: {len(self.base_feature_columns)}", file=sys.stderr)
            print(f"[OK] Total features: {len(self.feature_columns)}", file=sys.stderr)
            print(f"[OK] Optimal threshold: {self.optimal_threshold:.3f}", file=sys.stderr)
            
            return True
            
        except Exception as e:
            raise Exception(f"Failed to load ensemble models: {str(e)}")
    
    def engineer_features(self, df):
        """Apply the same feature engineering as training"""
        df = df.copy()
        
        # Ratio features
        if 'koi_prad' in df.columns and 'koi_srad' in df.columns:
            df['radius_ratio'] = df['koi_prad'] / (df['koi_srad'] + 1e-10)
        
        if 'koi_depth' in df.columns and 'koi_duration' in df.columns:
            df['signal_strength'] = df['koi_depth'] * df['koi_duration']
        
        # Log transformations
        if 'koi_insol' in df.columns:
            df['log_insol'] = np.log10(df['koi_insol'] + 1)
        
        if 'koi_period' in df.columns:
            df['log_period'] = np.log10(df['koi_period'] + 1)
        
        # SNR per transit
        if 'koi_model_snr' in df.columns and 'koi_num_transits' in df.columns:
            df['snr_per_transit'] = df['koi_model_snr'] / (df['koi_num_transits'] + 1)
        
        # Habitability metric
        if 'koi_prad' in df.columns and 'koi_teq' in df.columns:
            df['habitability_metric'] = df['koi_prad'] * np.exp(-np.abs(df['koi_teq'] - 288) / 100)
        
        return df
    
    def prepare_features(self, features_dict):
        """Prepare features - NO IMPUTATION, just handle missing values properly"""
        if self.feature_columns is None or self.base_feature_columns is None:
            raise Exception("Models not loaded. Call load_models() first.")
        
        # Count missing values for quality assessment
        missing_count = sum(1 for f in self.base_feature_columns 
                           if f not in features_dict or pd.isna(features_dict.get(f)))
        missing_fraction = missing_count / len(self.base_feature_columns)
        
        # Warn if too many missing values
        if missing_fraction > 0.3:
            print(f"[WARNING] {missing_fraction:.1%} of features are missing. Prediction quality may be degraded.", 
                  file=sys.stderr)
        
        # Create DataFrame with base features
        df_base = pd.DataFrame([features_dict])
        
        # Extract base features - use training mean for missing values (NOT imputation)
        base_feature_values = []
        for i, col in enumerate(self.base_feature_columns):
            if col in df_base.columns and not pd.isna(df_base[col].values[0]):
                base_feature_values.append(df_base[col].values[0])
            else:
                # Use the training mean for this feature
                if self.feature_means is not None and i < len(self.feature_means):
                    base_feature_values.append(self.feature_means[i])
                else:
                    # Fallback to 0 if no mean available
                    base_feature_values.append(0.0)
        
        # Create DataFrame with filled base features
        df_filled = pd.DataFrame([base_feature_values], columns=self.base_feature_columns)
        
        # Apply feature engineering
        df_engineered = self.engineer_features(df_filled)
        
        # Extract all 27 features in correct order
        final_feature_values = []
        for col in self.feature_columns:
            if col in df_engineered.columns:
                val = df_engineered[col].values[0]
                # Replace any NaN/Inf from engineering with 0
                if pd.isna(val) or np.isinf(val):
                    val = 0.0
                final_feature_values.append(val)
            else:
                final_feature_values.append(0.0)
        
        final_features = np.array(final_feature_values).reshape(1, -1)
        
        # Scale features
        features_scaled = self.scaler.transform(final_features)
        
        return features_scaled, missing_fraction
    
    def predict(self, features_dict):
        """Make ensemble prediction on new features"""
        if self.nn_model is None or self.xgb_model is None or self.lgb_model is None:
            raise Exception("Models not loaded. Call load_models() first.")
        
        try:
            # Prepare features (no imputation, just mean filling)
            features_scaled, missing_fraction = self.prepare_features(features_dict)
            
            # Get predictions from each model
            xgb_proba = self.xgb_model.predict_proba(features_scaled)[0, 1]
            lgb_proba = self.lgb_model.predict_proba(features_scaled)[0, 1]
            nn_proba = self.nn_model.predict(features_scaled, verbose=0)[0, 0]
            
            # Ensemble prediction (weighted average)
            ensemble_proba = (
                self.ensemble_weights['xgb'] * xgb_proba +
                self.ensemble_weights['lgb'] * lgb_proba +
                self.ensemble_weights['nn'] * nn_proba
            )
            
            # Apply optimal threshold
            ensemble_pred = int(ensemble_proba > self.optimal_threshold)
            
            # Calculate confidence - reduce if many missing values
            raw_confidence = max(ensemble_proba, 1 - ensemble_proba)
            confidence = raw_confidence * (1 - 0.5 * missing_fraction)  # Penalty for missing data
            
            # Determine classification
            classification = 'Exoplanet' if ensemble_pred == 1 else 'Non-Planet'
            
            # Risk assessment
            risk_level = 'LOW'
            data_quality = 'GOOD' if missing_fraction < 0.1 else 'MODERATE' if missing_fraction < 0.3 else 'POOR'
            
            if ensemble_pred == 1:
                if confidence > 0.9 and missing_fraction < 0.1:
                    risk_level = 'HIGH'
                elif confidence > 0.75 and missing_fraction < 0.2:
                    risk_level = 'MEDIUM'
                else:
                    risk_level = 'LOW'
            
            return {
                'success': True,
                'model_type': 'ensemble',
                'prediction': ensemble_pred,
                'probability': float(ensemble_proba),
                'confidence': float(confidence),
                'classification': classification,
                'risk_level': risk_level,
                'data_quality': data_quality,
                'missing_fraction': float(missing_fraction),
                'optimal_threshold': float(self.optimal_threshold),
                'individual_predictions': {
                    'xgboost': float(xgb_proba),
                    'lightgbm': float(lgb_proba),
                    'neural_network': float(nn_proba)
                },
                'ensemble_weights': self.ensemble_weights,
                'interpretation': self._interpret_result(ensemble_pred, ensemble_proba, confidence, missing_fraction)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'model_type': 'ensemble'
            }
    
    def _interpret_result(self, prediction, probability, confidence, missing_fraction):
        """Provide human-readable interpretation"""
        quality_note = ""
        if missing_fraction > 0.2:
            quality_note = " Note: Significant missing data may affect accuracy."
        elif missing_fraction > 0.1:
            quality_note = " Note: Some missing data present."
        
        if prediction == 1:
            if confidence > 0.9:
                return f"Strong exoplanet candidate! Confidence: {confidence:.1%}.{quality_note}"
            elif confidence > 0.75:
                return f"Likely exoplanet candidate. Confidence: {confidence:.1%}. Recommend follow-up.{quality_note}"
            else:
                return f"Possible exoplanet. Confidence: {confidence:.1%}. Requires verification.{quality_note}"
        else:
            if confidence > 0.9:
                return f"Very likely a false positive. Confidence: {confidence:.1%}.{quality_note}"
            elif confidence > 0.75:
                return f"Probably not an exoplanet. Confidence: {confidence:.1%}.{quality_note}"
            else:
                return f"Uncertain classification. Confidence: {confidence:.1%}.{quality_note}"
    
    def batch_predict(self, features_list):
        """Make predictions on multiple feature dictionaries"""
        if self.nn_model is None:
            raise Exception("Models not loaded. Call load_models() first.")
        
        results = []
        for i, features_dict in enumerate(features_list):
            try:
                result = self.predict(features_dict)
                result['sample_id'] = i
                results.append(result)
            except Exception as e:
                results.append({
                    'success': False,
                    'sample_id': i,
                    'error': str(e),
                    'model_type': 'ensemble'
                })
        
        return results

def main():
    """Main function for command line usage"""
    if len(sys.argv) < 2:
        print(json.dumps({
            'success': False,
            'error': 'Usage: python kepler_predict.py <features_json> [model_path]'
        }))
        sys.exit(1)
    
    try:
        # Parse command line arguments
        features_json = sys.argv[1]
        model_path = sys.argv[2] if len(sys.argv) > 2 else 'python_scripts/models/kepler_improved_ensemble'
        
        # Parse features
        features_data = json.loads(features_json)
        
        # Check if batch or single prediction
        if isinstance(features_data, list):
            is_batch = True
        elif isinstance(features_data, dict):
            is_batch = False
        else:
            raise ValueError("Invalid features format. Expected dict or list of dicts.")
        
        # Initialize predictor
        predictor = KeplerPredictor(model_path=model_path)
        
        # Load models
        predictor.load_models()
        
        # Make prediction(s)
        if is_batch:
            result = predictor.batch_predict(features_data)
        else:
            result = predictor.predict(features_data)
        
        # Output result as JSON
        print(json.dumps(result, indent=2))
        
    except json.JSONDecodeError as e:
        print(json.dumps({
            'success': False,
            'error': f'Invalid JSON input: {str(e)}'
        }))
        sys.exit(1)
    
    except Exception as e:
        print(json.dumps({
            'success': False,
            'error': str(e)
        }))
        sys.exit(1)

if __name__ == "__main__":
    main()