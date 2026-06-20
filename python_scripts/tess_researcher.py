#!/usr/bin/env python3
"""
TESS Researcher Tools
Advanced analytics and model introspection for TESS ensemble
Usage: python tess_researcher.py <command> [args]
Commands:
  - model_stats: Get detailed model statistics and architecture info
  - batch_stats: Calculate enhanced statistics from batch prediction results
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

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

class TESSResearcher:
    def __init__(self, model_path='python_scripts/models/tess_latest_models.json'):
        self.model_path = model_path
        self.xgb_model = None
        self.lgb_model = None
        self.mlp_model = None
        self.metadata = None
    
    def load_models(self):
        """Load all models for analysis"""
        try:
            with open(self.model_path, 'r') as f:
                model_paths = json.load(f)
            
            # Load models
            self.xgb_model = xgb.XGBClassifier()
            self.xgb_model.load_model(model_paths['xgboost_model'])
            
            self.lgb_model = lgb.Booster(model_file=model_paths['lightgbm_model'])
            
            self.mlp_model = keras.models.load_model(model_paths['mlp_model'])
            
            with open(model_paths['metadata'], 'r') as f:
                self.metadata = json.load(f)
            
            return True
        except Exception as e:
            print(f"Error loading models: {str(e)}", file=sys.stderr)
            return False
    
    def get_model_statistics(self):
        """Get comprehensive model statistics"""
        if not self.load_models():
            return {'success': False, 'error': 'Failed to load models'}
        
        try:
            # Feature importance from XGBoost
            feature_importance = {}
            importance_values = self.xgb_model.feature_importances_
            for i, importance in enumerate(importance_values):
                if i < len(self.metadata['feature_columns']):
                    feature_importance[self.metadata['feature_columns'][i]] = float(importance)
            
            # Sort by importance
            sorted_features = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
            
            # Neural network architecture
            nn_total_params = self.mlp_model.count_params()
            nn_layers = []
            for layer in self.mlp_model.layers:
                layer_info = {
                    'name': layer.name,
                    'type': layer.__class__.__name__,
                    'trainable': layer.trainable
                }
                if hasattr(layer, 'units'):
                    layer_info['units'] = layer.units
                if hasattr(layer, 'activation'):
                    layer_info['activation'] = layer.activation.__name__ if hasattr(layer.activation, '__name__') else str(layer.activation)
                nn_layers.append(layer_info)
            
            # XGBoost info
            xgb_info = {
                'n_estimators': int(self.xgb_model.n_estimators) if hasattr(self.xgb_model, 'n_estimators') else 'N/A',
                'max_depth': int(self.xgb_model.max_depth) if hasattr(self.xgb_model, 'max_depth') else 'N/A',
                'learning_rate': float(self.xgb_model.learning_rate) if hasattr(self.xgb_model, 'learning_rate') else 'N/A'
            }
            
            # LightGBM info
            lgb_info = {
                'n_estimators': self.lgb_model.num_trees(),
                'num_leaves': self.lgb_model.params.get('num_leaves', 'N/A')
            }
            
            return {
                'success': True,
                'mission': 'TESS',
                'model_info': {
                    'model_version': self.metadata.get('model_version', 'TESS_v1.0'),
                    'training_date': self.metadata.get('training_date', 'Unknown'),
                    'total_features': self.metadata.get('n_features', len(self.metadata['feature_columns'])),
                    'optimal_threshold': self.metadata.get('best_threshold', 0.5),
                    'ensemble_weights': self.metadata.get('ensemble_weights', [0.4, 0.4, 0.2])
                },
                'performance_metrics': self.metadata.get('performance_metrics', {}),
                'xgboost': xgb_info,
                'lightgbm': lgb_info,
                'neural_network': {
                    'total_parameters': nn_total_params,
                    'architecture': nn_layers
                },
                'top_features': dict(list(sorted_features.items())[:20]),
                'feature_categories': self._categorize_features(sorted_features)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Failed to generate statistics: {str(e)}'
            }
    
    def _categorize_features(self, features):
        """Categorize features by type"""
        categories = {
            'planetary': [],
            'stellar': [],
            'transit': [],
            'engineered': []
        }
        
        for feature, importance in features.items():
            if feature.startswith('pl_'):
                categories['planetary'].append({'name': feature, 'importance': importance})
            elif feature.startswith('st_'):
                categories['stellar'].append({'name': feature, 'importance': importance})
            elif 'tran' in feature or 'depth' in feature or 'duration' in feature:
                categories['transit'].append({'name': feature, 'importance': importance})
            else:
                categories['engineered'].append({'name': feature, 'importance': importance})
        
        return categories
    
    def calculate_batch_statistics(self, results):
        """Calculate enhanced statistics from batch prediction results"""
        try:
            df = pd.DataFrame(results)
            
            # Filter successful predictions
            df_success = df[df.get('error', pd.Series([None]*len(df))).isna()].copy()
            
            if len(df_success) == 0:
                return {
                    'success': False,
                    'error': 'No successful predictions to analyze'
                }
            
            # Basic statistics
            total_processed = len(df_success)
            candidates = df_success[df_success['prediction'] == 1]
            false_positives = df_success[df_success['prediction'] == 0]
            
            # Confidence metrics
            confidence_metrics = {
                'mean': float(df_success['confidence'].mean()),
                'median': float(df_success['confidence'].median()),
                'std': float(df_success['confidence'].std()),
                'min': float(df_success['confidence'].min()),
                'max': float(df_success['confidence'].max())
            }
            
            # Model agreement analysis
            if 'individual_predictions' in df_success.columns:
                agreements = []
                for _, row in df_success.iterrows():
                    if isinstance(row['individual_predictions'], dict):
                        preds = row['individual_predictions']
                        xgb_pred = 1 if preds.get('xgboost', 0.5) > 0.5 else 0
                        lgb_pred = 1 if preds.get('lightgbm', 0.5) > 0.5 else 0
                        nn_pred = 1 if preds.get('neural_network', 0.5) > 0.5 else 0
                        
                        total_agree = sum([xgb_pred, lgb_pred, nn_pred])
                        agreements.append(total_agree)
                
                model_agreement = {
                    'all_3_agree': int(sum(1 for x in agreements if x == 3 or x == 0)),
                    'at_least_2_agree': int(sum(1 for x in agreements if x >= 2 or x <= 1)),
                    'consensus_rate': float(sum(1 for x in agreements if x == 3 or x == 0) / len(agreements)) if agreements else 0.0
                }
            else:
                model_agreement = None
            
            # Data quality analysis
            quality_counts = df_success['data_quality'].value_counts().to_dict()
            data_quality = {
                'good': int(quality_counts.get('GOOD', 0)),
                'moderate': int(quality_counts.get('MODERATE', 0)),
                'poor': int(quality_counts.get('POOR', 0)),
                'avg_completeness': float(1 - df_success['missing_fraction'].mean())
            }
            
            # Priority distribution
            priority_counts = candidates['risk_level'].value_counts().to_dict()
            priority_distribution = {
                'high_priority': int(priority_counts.get('HIGH', 0)),
                'medium_priority': int(priority_counts.get('MEDIUM', 0)),
                'low_priority': int(priority_counts.get('LOW', 0))
            }
            
            # TESS-specific: Analyze JWST follow-up targets
            jwst_candidates = []
            if 'st_tmag' in candidates.columns:
                jwst_candidates = candidates[
                    (candidates['st_tmag'] < 10) & 
                    (candidates['confidence'] > 0.85) &
                    (candidates['risk_level'] == 'HIGH')
                ]
            
            # Planetary characteristics
            planetary_chars = {}
            if len(candidates) > 0:
                if 'pl_orbper' in candidates.columns:
                    valid_periods = candidates['pl_orbper'].dropna()
                    if len(valid_periods) > 0:
                        planetary_chars['orbital_periods'] = {
                            'count': int(len(valid_periods)),
                            'mean_days': float(valid_periods.mean()),
                            'median_days': float(valid_periods.median()),
                            'range': [float(valid_periods.min()), float(valid_periods.max())]
                        }
                
                if 'pl_rade' in candidates.columns:
                    valid_radii = candidates['pl_rade'].dropna()
                    if len(valid_radii) > 0:
                        planetary_chars['planet_radii'] = {
                            'count': int(len(valid_radii)),
                            'mean_earth_radii': float(valid_radii.mean()),
                            'median_earth_radii': float(valid_radii.median()),
                            'range': [float(valid_radii.min()), float(valid_radii.max())]
                        }
                
                if 'pl_eqt' in candidates.columns:
                    valid_temps = candidates['pl_eqt'].dropna()
                    if len(valid_temps) > 0:
                        planetary_chars['equilibrium_temps'] = {
                            'count': int(len(valid_temps)),
                            'mean_kelvin': float(valid_temps.mean()),
                            'median_kelvin': float(valid_temps.median()),
                            'range': [float(valid_temps.min()), float(valid_temps.max())]
                        }
            
            # Generate recommendations
            recommendations = []
            
            if priority_distribution['high_priority'] > 0:
                recommendations.append(f"{priority_distribution['high_priority']} high-priority targets identified for immediate JWST follow-up")
            
            if len(jwst_candidates) > 0:
                recommendations.append(f"{len(jwst_candidates)} bright star exoplanets (Tmag < 10) suitable for atmospheric characterization")
            
            if data_quality['poor'] > total_processed * 0.2:
                recommendations.append("Consider improving data quality - 20%+ of targets have poor completeness")
            
            if confidence_metrics['mean'] < 0.75:
                recommendations.append("Average confidence is relatively low - recommend validation with additional observations")
            
            if model_agreement and model_agreement['consensus_rate'] < 0.7:
                recommendations.append("Low model consensus - predictions may benefit from human expert review")
            
            return {
                'success': True,
                'mission': 'TESS',
                'summary': {
                    'total_processed': total_processed,
                    'exoplanet_candidates': len(candidates),
                    'false_positives': len(false_positives),
                    'detection_rate': float(len(candidates) / total_processed) if total_processed > 0 else 0.0,
                    'jwst_ready_targets': len(jwst_candidates) if len(jwst_candidates) > 0 else 0
                },
                'confidence_metrics': confidence_metrics,
                'model_agreement': model_agreement,
                'data_quality': data_quality,
                'priority_distribution': priority_distribution,
                'planetary_characteristics': planetary_chars,
                'recommendations': recommendations,
                'timestamp': pd.Timestamp.now().isoformat()
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Failed to calculate batch statistics: {str(e)}'
            }

def main():
    """Main entry point for researcher commands"""
    if len(sys.argv) < 2:
        print(json.dumps({
            'success': False,
            'error': 'Usage: python tess_researcher.py <command> [args]'
        }))
        sys.exit(1)
    
    command = sys.argv[1].lower()
    researcher = TESSResearcher()
    
    if command == 'model_stats':
        result = researcher.get_model_statistics()
        print(json.dumps(result, indent=2))
    
    elif command == 'batch_stats':
        if len(sys.argv) < 3:
            print(json.dumps({
                'success': False,
                'error': 'batch_stats requires results JSON as argument'
            }))
            sys.exit(1)
        
        try:
            results_json = sys.argv[2]
            results = json.loads(results_json)
            result = researcher.calculate_batch_statistics(results)
            print(json.dumps(result, indent=2))
        except json.JSONDecodeError as e:
            print(json.dumps({
                'success': False,
                'error': f'Invalid JSON input: {str(e)}'
            }))
            sys.exit(1)
    
    else:
        print(json.dumps({
            'success': False,
            'error': f'Unknown command: {command}. Available: model_stats, batch_stats'
        }))
        sys.exit(1)

if __name__ == "__main__":
    main()