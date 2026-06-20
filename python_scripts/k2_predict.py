#!/usr/bin/env python3
"""
K2 Exoplanet Prediction Script
Loads trained ensemble model and makes predictions on new data
Usage: python k2_predict.py <features_json> [model_path]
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

class K2Predictor:
    def __init__(self, model_path='python_scripts/models/k2-best_model'):
        self.model_path = model_path
        self.lgb_model = None
        self.scaler = None
        self.encoder = None
        self.feature_selector = None
        self.feature_columns = None
        self.optimal_threshold = 0.5
        self.feature_means = None
    
    def load_models(self):
        """Load the trained LightGBM model and preprocessing objects"""
        try:
            # Load LightGBM model
            self.lgb_model = joblib.load(f'{self.model_path}_LightGBM.pkl')
            print(f"[OK] Loaded LightGBM model", file=sys.stderr)
            
            # Load preprocessing objects
            base_path = self.model_path.replace('-best_model', '')
            self.scaler = joblib.load(f'{base_path}-scaler.pkl')
            self.encoder = joblib.load(f'{base_path}-encoder.pkl')
            self.feature_selector = joblib.load(f'{base_path}-feature_selector.pkl')
            
            print(f"[OK] Loaded scaler", file=sys.stderr)
            print(f"[OK] Loaded encoder", file=sys.stderr)
            print(f"[OK] Loaded feature selector", file=sys.stderr)
            
            # DIAGNOSTIC: Check what scaler knows
            if hasattr(self.scaler, 'feature_names_in_'):
                print(f"[DEBUG] Scaler feature names: {self.scaler.feature_names_in_}", file=sys.stderr)
            
            if hasattr(self.scaler, 'n_features_in_'):
                print(f"[DEBUG] Scaler expects {self.scaler.n_features_in_} features", file=sys.stderr)
            
            # Check feature selector
            if hasattr(self.feature_selector, 'get_support'):
                selected_features = self.feature_selector.get_support(indices=True)
                print(f"[DEBUG] Feature selector keeps {len(selected_features)} features from {self.feature_selector.n_features_in_}", file=sys.stderr)
            
            self.feature_columns = None
            
            if hasattr(self.scaler, 'mean_'):
                self.feature_means = self.scaler.mean_

            print(f"[OK] Model loaded successfully", file=sys.stderr)
            print(f"[OK] Optimal threshold: {self.optimal_threshold:.3f}", file=sys.stderr)

            return True
            
        except Exception as e:
            raise Exception(f"Failed to load models: {str(e)}")
    
    
    def prepare_features(self, features_dict):
        """Prepare features - handle missing values properly"""
        
        # Get the exact feature names the scaler expects
        expected_features = ['sy_snum', 'sy_pnum', 'sy_mnum', 'disc_year', 'pl_orbper', 'pl_orbpererr1',
        'pl_orbpererr2', 'pl_orbperlim', 'pl_orbsmax', 'pl_orbsmaxerr1',
        'pl_orbsmaxerr2', 'pl_orbsmaxlim', 'pl_rade', 'pl_radeerr1', 'pl_radeerr2',
        'pl_radelim', 'pl_radj', 'pl_radjerr1', 'pl_radjerr2', 'pl_radjlim',
        'pl_masse', 'pl_masseerr1', 'pl_masseerr2', 'pl_masselim', 'pl_massj',
        'pl_massjerr1', 'pl_massjerr2', 'pl_massjlim', 'pl_msinie', 'pl_msinieerr1',
        'pl_msinieerr2', 'pl_msinielim', 'pl_msinij', 'pl_msinijerr1',
        'pl_msinijerr2', 'pl_msinijlim', 'pl_cmasse', 'pl_cmasseerr1',
        'pl_cmasseerr2', 'pl_cmasselim', 'pl_cmassj', 'pl_cmassjerr1',
        'pl_cmassjerr2', 'pl_cmassjlim', 'pl_bmasse', 'pl_bmasseerr1',
        'pl_bmasseerr2', 'pl_bmasselim', 'pl_bmassj', 'pl_bmassjerr1',
        'pl_bmassjerr2', 'pl_bmassjlim', 'pl_dens', 'pl_denserr1', 'pl_denserr2',
        'pl_denslim', 'pl_orbeccen', 'pl_orbeccenerr1', 'pl_orbeccenerr2',
        'pl_orbeccenlim', 'pl_insol', 'pl_insolerr1', 'pl_insolerr2', 'pl_insollim',
        'pl_eqt', 'pl_eqterr1', 'pl_eqterr2', 'pl_eqtlim', 'pl_orbincl',
        'pl_orbinclerr1', 'pl_orbinclerr2', 'pl_orbincllim', 'pl_tranmid',
        'pl_tranmiderr1', 'pl_tranmiderr2', 'pl_tranmidlim', 'pl_imppar',
        'pl_impparerr1', 'pl_impparerr2', 'pl_impparlim', 'pl_trandep',
        'pl_trandeperr1', 'pl_trandeperr2', 'pl_trandeplim', 'pl_trandur',
        'pl_trandurerr1', 'pl_trandurerr2', 'pl_trandurlim', 'pl_ratdor',
        'pl_ratdorerr1', 'pl_ratdorerr2', 'pl_ratdorlim', 'pl_ratror',
        'pl_ratrorerr1', 'pl_ratrorerr2', 'pl_ratrorlim', 'pl_occdep', 'pl_occdeplim',
        'pl_orbtper', 'pl_orbtpererr1', 'pl_orbtpererr2', 'pl_orbtperlim',
        'pl_orblper', 'pl_orblpererr1', 'pl_orblpererr2', 'pl_orblperlim', 'pl_rvamp',
        'pl_rvamperr1', 'pl_rvamperr2', 'pl_rvamplim', 'pl_projobliq',
        'pl_projobliqerr1', 'pl_projobliqerr2', 'pl_projobliqlim', 'pl_trueobliq',
        'pl_trueobliqerr1', 'pl_trueobliqerr2', 'pl_trueobliqlim', 'st_teff',
        'st_tefferr1', 'st_tefferr2', 'st_tefflim', 'st_rad', 'st_raderr1',
        'st_raderr2', 'st_radlim', 'st_mass', 'st_masserr1', 'st_masserr2',
        'st_masslim', 'st_met', 'st_meterr1', 'st_meterr2', 'st_metlim', 'st_lum',
        'st_lumerr1', 'st_lumerr2', 'st_lumlim', 'st_logg', 'st_loggerr1',
        'st_loggerr2', 'st_logglim', 'st_age', 'st_ageerr1', 'st_ageerr2', 'st_agelim',
        'st_dens', 'st_denserr1', 'st_denserr2', 'st_denslim', 'st_vsin',
        'st_vsinerr1', 'st_vsinerr2', 'st_vsinlim', 'st_rotp', 'st_rotperr1',
        'st_rotperr2', 'st_rotplim', 'st_radv', 'st_radverr1', 'st_radverr2',
        'st_radvlim', 'ra', 'dec', 'glat', 'glon', 'elat', 'elon', 'sy_pm', 'sy_pmerr1',
        'sy_pmerr2', 'sy_pmra', 'sy_pmraerr1', 'sy_pmraerr2', 'sy_pmdec',
        'sy_pmdecerr1', 'sy_pmdecerr2', 'sy_dist', 'sy_disterr1', 'sy_disterr2',
        'sy_plx', 'sy_plxerr1', 'sy_plxerr2', 'sy_bmag', 'sy_bmagerr1', 'sy_bmagerr2',
        'sy_vmag', 'sy_vmagerr1', 'sy_vmagerr2', 'sy_jmag', 'sy_jmagerr1',
        'sy_jmagerr2', 'sy_hmag', 'sy_hmagerr1', 'sy_hmagerr2', 'sy_kmag',
        'sy_kmagerr1', 'sy_kmagerr2', 'sy_umag', 'sy_umagerr1', 'sy_umagerr2',
        'sy_gmag', 'sy_gmagerr1', 'sy_gmagerr2', 'sy_rmag', 'sy_rmagerr1',
        'sy_rmagerr2', 'sy_imag', 'sy_imagerr1', 'sy_imagerr2', 'sy_zmag',
        'sy_zmagerr1', 'sy_zmagerr2', 'sy_w1mag', 'sy_w1magerr1', 'sy_w1magerr2',
        'sy_w2mag', 'sy_w2magerr1', 'sy_w2magerr2', 'sy_w3mag', 'sy_w3magerr1',
        'sy_w3magerr2', 'sy_w4mag', 'sy_w4magerr1', 'sy_w4magerr2', 'sy_tmag',
        'sy_tmagerr1', 'sy_tmagerr2', 'sy_kepmag', 'st_nphot', 'st_nrvc', 'st_nspec',
        'pl_nespec', 'pl_ntranspec', 'pl_ndispec']
        
        # Create DataFrame with expected features in exact order
        feature_values = []
        for col in expected_features:
            val = features_dict.get(col, 0.0)
            # Convert to float, use 0 if missing/invalid
            try:
                feature_values.append(float(val) if val not in [None, '', 'nan'] else 0.0)
            except:
                feature_values.append(0.0)
        
        df = pd.DataFrame([feature_values], columns=expected_features)
        
        # Add the 6 engineered features
        df['calc_density'] = df['pl_masse'] / (df['pl_rade']**3 + 1e-10)
        df['mass_radius_ratio'] = df['pl_masse'] / (df['pl_rade'] + 1e-10)
        df['normalized_insolation'] = df['pl_insol'] / (df['pl_orbper'] + 1e-10)
        df['period_mass_ratio'] = df['pl_orbper'] / (df['pl_masse'] + 1e-10)
        df['radius_ratio_sq'] = (df['pl_rade'] / (df['st_rad'] + 1e-10)) ** 2
        df['ecc_period_product'] = df['pl_orbeccen'] * df['pl_orbper']
        
        # Now we have exactly 241 features
        all_features = df.values
        
        print(f"[DEBUG] Final features: {all_features.shape[1]}", file=sys.stderr)
        
        # Scale
        features_scaled = self.scaler.transform(all_features)
        
        # Feature select (241 → 50)
        features_selected = self.feature_selector.transform(features_scaled)
        
        # Calculate missing fraction
        missing_count = sum(1 for col in expected_features if features_dict.get(col) in [None, '', 'nan'])
        missing_fraction = missing_count / len(expected_features)
        
        return features_selected, missing_fraction
    
    def predict(self, features_dict):
        """Make prediction on new features"""
        if self.lgb_model is None:
            raise Exception("Models not loaded. Call load_models() first.")
        
        try:
            # Prepare features
            features_scaled, missing_fraction = self.prepare_features(features_dict)
            
            # Get prediction from LightGBM
            lgb_proba = self.lgb_model.predict_proba(features_scaled)[0, 1]
            
            # Apply optimal threshold
            prediction = int(lgb_proba > self.optimal_threshold)
            
            # Calculate confidence
            raw_confidence = max(lgb_proba, 1 - lgb_proba)
            confidence = raw_confidence * (1 - 0.5 * missing_fraction)
            
            # Classification
            classification = 'Exoplanet' if prediction == 1 else 'Non-Planet'
            
            # Risk assessment
            risk_level = 'LOW'
            data_quality = 'GOOD' if missing_fraction < 0.1 else 'MODERATE' if missing_fraction < 0.3 else 'POOR'
            
            if prediction == 1:
                if confidence > 0.9 and missing_fraction < 0.1:
                    risk_level = 'HIGH'
                elif confidence > 0.75 and missing_fraction < 0.2:
                    risk_level = 'MEDIUM'
                else:
                    risk_level = 'LOW'
            
            return {
                'success': True,
                'model_type': 'lightgbm',
                'prediction': prediction,
                'probability': float(lgb_proba),
                'confidence': float(confidence),
                'classification': classification,
                'risk_level': risk_level,
                'data_quality': data_quality,
                'missing_fraction': float(missing_fraction),
                'optimal_threshold': float(self.optimal_threshold),
                'individual_predictions': {
                    'lightgbm': float(lgb_proba),
                    'xgboost': float(lgb_proba),  # Same for compatibility
                    'neural_network': float(lgb_proba)  # Same for compatibility
                },
                'ensemble_weights': {'lgb': 1.0, 'xgb': 0.0, 'nn': 0.0},
                'interpretation': self._interpret_result(prediction, lgb_proba, confidence, missing_fraction)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'model_type': 'lightgbm'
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
        if self.lgb_model is None:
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
                    'model_type': 'lightgbm'
                })
        
        return results

def main():
    """Main function for command line usage"""
    if len(sys.argv) < 2:
        print(json.dumps({
            'success': False,
            'error': 'Usage: python k2_predict.py <features_json> [model_path]'
        }))
        sys.exit(1)
    
    try:
        # Parse command line arguments
        features_json = sys.argv[1]
        model_path = sys.argv[2] if len(sys.argv) > 2 else 'python_scripts/models/k2-best_model'
        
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
        predictor = K2Predictor(model_path=model_path)
        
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