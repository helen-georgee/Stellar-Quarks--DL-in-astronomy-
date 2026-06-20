#!/usr/bin/env python3
"""
TESS Exoplanet Prediction Script
Loads trained ensemble model and makes predictions on new TESS data
Usage: python tess_predict.py <features_json> [model_path]
"""

import sys
import json
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# Disable GPU for prediction (faster startup)
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Fix Windows encoding issues
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

class TESSPredictor:
    def __init__(self, model_path='python_scripts/models/tess_latest_models.json'):
        self.model_path = model_path
        self.xgb_model = None
        self.lgb_model = None
        self.mlp_model = None
        self.mlp_scaler = None
        self.metadata = None
        self.feature_columns = None
        self.base_feature_columns = None
        self.optimal_threshold = 0.5
        self.ensemble_weights = None
    
    def load_models(self):
        """Load the trained ensemble models and preprocessing objects"""
        try:
            # Load model paths from JSON
            with open(self.model_path, 'r') as f:
                model_paths = json.load(f)
            
            print(f"[OK] Loaded model paths configuration", file=sys.stderr)
            
            # Load XGBoost model
            self.xgb_model = xgb.XGBClassifier()
            self.xgb_model.load_model(model_paths['xgboost_model'])
            print(f"[OK] Loaded XGBoost model", file=sys.stderr)
            
            # Load LightGBM model
            self.lgb_model = lgb.Booster(model_file=model_paths['lightgbm_model'])
            print(f"[OK] Loaded LightGBM model", file=sys.stderr)
            
            # Load MLP model
            self.mlp_model = keras.models.load_model(model_paths['mlp_model'])
            print(f"[OK] Loaded Deep MLP model", file=sys.stderr)
            
            # Load MLP scaler
            self.mlp_scaler = joblib.load(model_paths['mlp_scaler'])
            print(f"[OK] Loaded MLP scaler", file=sys.stderr)
            
            
            # Load metadata
            with open(model_paths['metadata'], 'r') as f:
                self.metadata = json.load(f)
            
            self.feature_columns = self.metadata['feature_columns']
            self.optimal_threshold = self.metadata.get('best_threshold', 0.5)
            self.ensemble_weights = self.metadata.get('ensemble_weights', [0.4, 0.4, 0.2])
            
            print(f"[OK] Loaded metadata", file=sys.stderr)
            print(f"[OK] Total features: {len(self.feature_columns)}", file=sys.stderr)
            print(f"[OK] Optimal threshold: {self.optimal_threshold:.3f}", file=sys.stderr)
            print(f"[OK] Ensemble weights: XGB={self.ensemble_weights[0]}, LGB={self.ensemble_weights[1]}, MLP={self.ensemble_weights[2]}", file=sys.stderr)
            
            # Identify base vs engineered features
            engineered_features = [
                'radius_ratio', 'radius_ratio_squared', 'signal_strength',
                'orbital_frequency', 'orbital_distance', 'temp_ratio',
                'log_insol', 'habitable_zone_score', 'transit_duty_cycle', 'proper_motion'
            ]
            self.base_feature_columns = [f for f in self.feature_columns if f not in engineered_features]
            
            print(f"[OK] Base features: {len(self.base_feature_columns)}", file=sys.stderr)
            
            # Calculate feature means from imputer for missing value handling
            
            return True
            
        except Exception as e:
            raise Exception(f"Failed to load TESS ensemble models: {str(e)}")
    
    def engineer_features(self, df):
        """Apply the same feature engineering as training (TESS-specific)"""
        df = df.copy()
        
        # Planet-to-star radius ratio (very important for transit detection)
        if 'pl_rade' in df.columns and 'st_rad' in df.columns:
            df['radius_ratio'] = df['pl_rade'] / (df['st_rad'] * 109.1 + 1e-10)
            df['radius_ratio_squared'] = df['radius_ratio'] ** 2
        else:
            df['radius_ratio'] = 0.0
            df['radius_ratio_squared'] = 0.0
        
        # Transit signal strength
        if 'pl_trandep' in df.columns and 'pl_trandurh' in df.columns:
            df['signal_strength'] = df['pl_trandep'] * df['pl_trandurh']
        else:
            df['signal_strength'] = 0.0
        
        # Orbital characteristics
        if 'pl_orbper' in df.columns:
            df['orbital_frequency'] = 1 / (df['pl_orbper'] + 1e-10)
            if 'st_rad' in df.columns:
                df['orbital_distance'] = (df['pl_orbper'] ** (2/3)) * (df['st_rad'] ** (1/3))
            else:
                df['orbital_distance'] = 0.0
        else:
            df['orbital_frequency'] = 0.0
            df['orbital_distance'] = 0.0
        
        # Temperature ratio
        if 'pl_eqt' in df.columns and 'st_teff' in df.columns:
            df['temp_ratio'] = df['pl_eqt'] / (df['st_teff'] + 1e-10)
        else:
            df['temp_ratio'] = 0.0
        
        # Insolation in habitable zone context
        if 'pl_insol' in df.columns:
            df['log_insol'] = np.log10(df['pl_insol'] + 1)
            df['habitable_zone_score'] = np.exp(-((df['pl_insol'] - 1) ** 2) / 2)
        else:
            df['log_insol'] = 0.0
            df['habitable_zone_score'] = 0.0
        
        # Transit geometry
        if 'pl_trandurh' in df.columns and 'pl_orbper' in df.columns:
            df['transit_duty_cycle'] = df['pl_trandurh'] / ((df['pl_orbper'] * 24) + 1e-10)
        else:
            df['transit_duty_cycle'] = 0.0
        
        # Stellar motion (potential indicator of planetary system)
        if 'st_pmra' in df.columns and 'st_pmdec' in df.columns:
            df['proper_motion'] = np.sqrt(df['st_pmra']**2 + df['st_pmdec']**2)
        else:
            df['proper_motion'] = 0.0
        
        return df
    
    def prepare_features(self, features_dict, completeness_threshold=0.70):
        """Prepare features with completeness validation (NO IMPUTATION)"""
        if self.feature_columns is None or self.base_feature_columns is None:
            raise Exception("Models not loaded. Call load_models() first.")
        
        # Check completeness of BASE features
        base_present_count = sum(
            1 for col in self.base_feature_columns 
            if col in features_dict 
            and features_dict.get(col) is not None 
            and not pd.isna(features_dict.get(col))
        )
        
        completeness = base_present_count / len(self.base_feature_columns)
        
        # REJECT if insufficient
        if completeness < completeness_threshold:
            raise ValueError(
                f"INSUFFICIENT DATA QUALITY: Only {completeness:.1%} complete. "
                f"Need ≥{completeness_threshold:.0%}."
            )
        
        # Build base features
        base_vals = [features_dict.get(col, 0) if not pd.isna(features_dict.get(col, np.nan)) else 0 
                    for col in self.base_feature_columns]
        
        df_base = pd.DataFrame([base_vals], columns=self.base_feature_columns)
        
        # Engineer features
        df_eng = self.engineer_features(df_base)
        
        # Extract in correct order
        final_vals = []
        for col in self.feature_columns:
            val = df_eng[col].values[0] if col in df_eng.columns else 0
            final_vals.append(0.0 if pd.isna(val) or np.isinf(val) else float(val))
        
        return np.array([final_vals]), completeness
    
    # LINE ~220-280: CORRECTED predict() method
    def predict(self, features_dict):
        """Make ensemble prediction on new TESS features"""
        if self.xgb_model is None or self.lgb_model is None or self.mlp_model is None:
            raise Exception("Models not loaded. Call load_models() first.")
        
        try:
            # Prepare features (will raise ValueError if insufficient data)
            features, completeness = self.prepare_features(features_dict)

            print(f"[DEBUG] Features shape: {features.shape}", file=sys.stderr)
            print(f"[DEBUG] Expected feature count: {len(self.feature_columns)}", file=sys.stderr)
            
            # Get predictions from each model
            features_df = pd.DataFrame(features, columns=self.feature_columns)
            xgb_proba = self.xgb_model.predict_proba(features_df)[0, 1]
            lgb_proba = self.lgb_model.predict(features)[0]
            
            # Scale features for MLP
            features_scaled = self.mlp_scaler.transform(features)
            mlp_proba = self.mlp_model.predict(features_scaled, verbose=0)[0, 0]
            
            # Ensemble prediction (weighted average) - THIS WAS MISSING
            ensemble_proba = (
                self.ensemble_weights[0] * xgb_proba +
                self.ensemble_weights[1] * lgb_proba +
                self.ensemble_weights[2] * mlp_proba
            )
            
            # Apply optimal threshold
            ensemble_pred = int(ensemble_proba > self.optimal_threshold)
            
            # Calculate confidence - reduce if close to threshold
            raw_confidence = max(ensemble_proba, 1 - ensemble_proba)
            confidence = raw_confidence * (0.9 + 0.1 * completeness)
            
            # Determine classification
            classification = 'Exoplanet' if ensemble_pred == 1 else 'Non-Planet'
            
            # Risk assessment
            risk_level = 'LOW'
            data_quality = 'EXCELLENT' if completeness >= 0.95 else 'GOOD' if completeness >= 0.85 else 'ACCEPTABLE'
            
            if ensemble_pred == 1:
                st_tmag = features_dict.get('st_tmag', 15)
                if confidence > 0.85 and st_tmag < 10 and completeness >= 0.90:
                    risk_level = 'HIGH'
                elif confidence > 0.75 and completeness >= 0.80:
                    risk_level = 'MEDIUM'
                else:
                    risk_level = 'LOW'
            
            return {
                'success': True,
                'model_type': 'ensemble',
                'mission': 'TESS',
                'prediction': ensemble_pred,
                'probability': float(ensemble_proba),
                'confidence': float(confidence),
                'classification': classification,
                'risk_level': risk_level,
                'data_quality': data_quality,
                'completeness': float(completeness),
                'optimal_threshold': float(self.optimal_threshold),
                'individual_predictions': {
                    'xgboost': float(xgb_proba),
                    'lightgbm': float(lgb_proba),
                    'neural_network': float(mlp_proba)
                },
                'ensemble_weights': {
                    'xgb': self.ensemble_weights[0],
                    'lgb': self.ensemble_weights[1],
                    'nn': self.ensemble_weights[2]
                },
                'interpretation': self._interpret_result(ensemble_pred, ensemble_proba, confidence, completeness, features_dict)
            }
            
        except ValueError as e:
            # Data quality error
            return {
                'success': False,
                'error': str(e),
                'error_type': 'INSUFFICIENT_DATA_QUALITY',
                'model_type': 'ensemble',
                'mission': 'TESS',
                'recommendation': 'Provide more complete measurements for reliable exoplanet detection'
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'model_type': 'ensemble',
                'mission': 'TESS'
            }
    
    def _interpret_result(self, prediction, probability, confidence, completeness, features_dict):
        """Provide human-readable interpretation (TESS-specific)"""
        quality_note = ""
        if completeness < 0.85:
            quality_note = f" Data completeness: {completeness:.0%}."
        
        # TESS-specific context
        st_tmag = features_dict.get('st_tmag', 15)
        jwst_note = ""
        if prediction == 1 and st_tmag < 10 and confidence > 0.85:
            jwst_note = " Excellent JWST follow-up candidate!"
        
        if prediction == 1:
            if confidence > 0.9:
                return f"Strong exoplanet candidate! Confidence: {confidence:.1%}.{jwst_note}{quality_note}"
            elif confidence > 0.75:
                return f"Likely exoplanet candidate. Confidence: {confidence:.1%}. Recommend follow-up.{jwst_note}{quality_note}"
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
        if self.xgb_model is None:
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
                    'model_type': 'ensemble',
                    'mission': 'TESS'
                })
        
        return results

def main():
    """Main function for command line usage"""
    if len(sys.argv) < 2:
        print(json.dumps({
            'success': False,
            'error': 'Usage: python tess_predict.py <features_json> [model_path]'
        }))
        sys.exit(1)
    
    try:
        # Parse command line arguments
        features_json = sys.argv[1]
        model_path = sys.argv[2] if len(sys.argv) > 2 else 'python_scripts/models/tess_latest_models.json'
        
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
        predictor = TESSPredictor(model_path=model_path)
        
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