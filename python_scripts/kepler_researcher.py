#!/usr/bin/env python3
"""
Kepler Researcher Tools
Provides model statistics, batch analysis, and training capabilities
Usage: python kepler_researcher.py <command> [args]
"""

import sys
import json
import numpy as np
import pandas as pd
import joblib
from tensorflow import keras
import warnings
warnings.filterwarnings('ignore')

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Fix Windows encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

class KeplerResearcher:
    def __init__(self, model_path='python_scripts/models/kepler_improved_ensemble'):
        self.model_path = model_path
        self.nn_model = None
        self.xgb_model = None
        self.lgb_model = None
        self.scaler = None
        self.feature_columns = None
        self.optimal_threshold = 0.5
        self.ensemble_weights = {'xgb': 0.35, 'lgb': 0.35, 'nn': 0.30}
    
    def load_models(self):
        """Load ensemble models"""
        try:
            self.nn_model = keras.models.load_model(f'{self.model_path}_nn.h5')
            
            ensemble_data = joblib.load(f'{self.model_path}_ensemble.pkl')
            self.xgb_model = ensemble_data['xgb_model']
            self.lgb_model = ensemble_data['lgb_model']
            self.scaler = ensemble_data['scaler']
            self.feature_columns = ensemble_data['feature_columns']
            self.optimal_threshold = ensemble_data['optimal_threshold']
            
            if 'ensemble_weights' in ensemble_data:
                self.ensemble_weights = ensemble_data['ensemble_weights']
            
            return True
        except Exception as e:
            raise Exception(f"Failed to load models: {str(e)}")
    
    def get_model_stats(self):
        """Get comprehensive model statistics"""
        if self.nn_model is None:
            self.load_models()
        
        # Neural Network Architecture
        nn_params = self.nn_model.count_params()
        nn_layers = len(self.nn_model.layers)
        
        # Get layer details
        layer_info = []
        for layer in self.nn_model.layers:
            layer_info.append({
                'name': layer.name,
                'type': layer.__class__.__name__,
                'params': layer.count_params(),
                'trainable': layer.trainable
            })
        
        # XGBoost stats
        xgb_trees = self.xgb_model.n_estimators if hasattr(self.xgb_model, 'n_estimators') else 'Unknown'
        xgb_depth = self.xgb_model.max_depth if hasattr(self.xgb_model, 'max_depth') else 'Unknown'
        
        # LightGBM stats
        lgb_trees = self.lgb_model.n_estimators if hasattr(self.lgb_model, 'n_estimators') else 'Unknown'
        lgb_leaves = self.lgb_model.num_leaves if hasattr(self.lgb_model, 'num_leaves') else 'Unknown'
        
        # Feature importance from XGBoost
        feature_importance = {}
        if hasattr(self.xgb_model, 'feature_importances_'):
            importances = self.xgb_model.feature_importances_
            top_indices = np.argsort(importances)[-10:][::-1]
            
            for idx in top_indices:
                if idx < len(self.feature_columns):
                    feature_importance[self.feature_columns[idx]] = float(importances[idx])
        
        stats = {
            'success': True,
            'model_info': {
                'architecture': 'Ensemble (XGBoost + LightGBM + Neural Network)',
                'ensemble_weights': self.ensemble_weights,
                'optimal_threshold': float(self.optimal_threshold),
                'total_features': len(self.feature_columns),
                'feature_list': self.feature_columns
            },
            'neural_network': {
                'total_parameters': int(nn_params),
                'total_layers': nn_layers,
                'trainable_parameters': sum([l['params'] for l in layer_info if l['trainable']]),
                'layer_details': layer_info
            },
            'xgboost': {
                'n_estimators': xgb_trees,
                'max_depth': xgb_depth,
                'weight_in_ensemble': self.ensemble_weights['xgb']
            },
            'lightgbm': {
                'n_estimators': lgb_trees,
                'num_leaves': lgb_leaves,
                'weight_in_ensemble': self.ensemble_weights['lgb']
            },
            'top_features': feature_importance,
            'training_details': {
                'cross_validation': '5-fold stratified',
                'data_augmentation': 'SMOTE-Tomek',
                'regularization': 'L2 + Dropout',
                'optimization': 'Threshold-optimized for F1 score'
            }
        }
        
        return stats
    
    def get_batch_statistics(self, results):
        """Calculate comprehensive batch statistics"""
        candidates = [r for r in results if r.get('prediction') == 1 and not r.get('error')]
        non_planets = [r for r in results if r.get('prediction') == 0 and not r.get('error')]
        errors = [r for r in results if r.get('error')]
        
        if not candidates:
            return {
                'success': True,
                'total_processed': len(results),
                'candidates': 0,
                'message': 'No exoplanet candidates found in this batch'
            }
        
        # Confidence distribution
        confidences = [r['confidence'] for r in candidates]
        
        # Model agreement analysis
        agreements = []
        for r in candidates:
            preds = r['individual_predictions']
            # Count how many models agree it's a planet (>0.5 probability)
            agreement = sum([1 for p in preds.values() if p > 0.5])
            agreements.append(agreement)
        
        # Quality distribution
        quality_counts = {'GOOD': 0, 'MODERATE': 0, 'POOR': 0}
        for r in candidates:
            quality_counts[r.get('data_quality', 'MODERATE')] += 1
        
        # Risk distribution
        risk_counts = {'HIGH': 0, 'MEDIUM': 0, 'LOW': 0}
        for r in candidates:
            risk_counts[r.get('risk_level', 'LOW')] += 1
        
        # Feature completeness
        missing_fractions = [r.get('missing_fraction', 0) for r in candidates]
        
        # Orbital characteristics (if available)
        periods = [r.get('koi_period') for r in candidates if r.get('koi_period') and not pd.isna(r.get('koi_period'))]
        radii = [r.get('koi_prad') for r in candidates if r.get('koi_prad') and not pd.isna(r.get('koi_prad'))]
        temps = [r.get('koi_teq') for r in candidates if r.get('koi_teq') and not pd.isna(r.get('koi_teq'))]
        
        stats = {
            'success': True,
            'batch_summary': {
                'total_processed': len(results),
                'exoplanet_candidates': len(candidates),
                'non_planets': len(non_planets),
                'processing_errors': len(errors),
                'detection_rate': len(candidates) / len(results) if results else 0
            },
            'confidence_metrics': {
                'mean': float(np.mean(confidences)),
                'median': float(np.median(confidences)),
                'std': float(np.std(confidences)),
                'min': float(np.min(confidences)),
                'max': float(np.max(confidences)),
                'percentiles': {
                    '25th': float(np.percentile(confidences, 25)),
                    '75th': float(np.percentile(confidences, 75)),
                    '90th': float(np.percentile(confidences, 90))
                }
            },
            'model_agreement': {
                'all_3_agree': agreements.count(3),
                'two_agree': agreements.count(2),
                'only_one': agreements.count(1),
                'consensus_rate': agreements.count(3) / len(agreements) if agreements else 0
            },
            'data_quality': {
                'good': quality_counts['GOOD'],
                'moderate': quality_counts['MODERATE'],
                'poor': quality_counts['POOR'],
                'avg_completeness': float(1 - np.mean(missing_fractions))
            },
            'priority_distribution': {
                'high_priority': risk_counts['HIGH'],
                'medium_priority': risk_counts['MEDIUM'],
                'low_priority': risk_counts['LOW']
            },
            'planetary_characteristics': {
                'orbital_periods': {
                    'count': len(periods),
                    'mean_days': float(np.mean(periods)) if periods else None,
                    'median_days': float(np.median(periods)) if periods else None,
                    'range': [float(np.min(periods)), float(np.max(periods))] if periods else None
                },
                'planet_radii': {
                    'count': len(radii),
                    'mean_earth_radii': float(np.mean(radii)) if radii else None,
                    'median_earth_radii': float(np.median(radii)) if radii else None
                },
                'equilibrium_temps': {
                    'count': len(temps),
                    'mean_kelvin': float(np.mean(temps)) if temps else None,
                    'median_kelvin': float(np.median(temps)) if temps else None
                }
            },
            'recommendations': self._generate_recommendations(
                len(candidates), risk_counts, quality_counts, np.mean(confidences) if confidences else 0
            )
        }
        
        return stats
    
    def _generate_recommendations(self, candidate_count, risk_counts, quality_counts, avg_confidence):
        """Generate actionable recommendations"""
        recommendations = []
        
        if risk_counts['HIGH'] > 0:
            recommendations.append(f"🌟 {risk_counts['HIGH']} high-priority candidates detected - recommend immediate JWST follow-up")
        
        if avg_confidence > 0.85:
            recommendations.append(f"✓ High average confidence ({avg_confidence:.1%}) indicates reliable detections")
        elif avg_confidence < 0.7:
            recommendations.append(f"⚠ Lower average confidence ({avg_confidence:.1%}) - consider additional observations")
        
        if quality_counts['POOR'] > candidate_count * 0.3:
            recommendations.append(f"⚠ {quality_counts['POOR']} candidates have poor data quality - reobservation recommended")
        
        if candidate_count > 20:
            recommendations.append(f"📊 Large batch ({candidate_count} candidates) - consider prioritization based on risk level")
        
        return recommendations

def main():
    if len(sys.argv) < 2:
        print(json.dumps({
            'success': False,
            'error': 'Usage: python kepler_researcher.py <command> [args]'
        }))
        sys.exit(1)
    
    command = sys.argv[1]
    
    try:
        researcher = KeplerResearcher()
        
        if command == 'model_stats':
            result = researcher.get_model_stats()
            print(json.dumps(result, indent=2))
        
        elif command == 'batch_stats':
            if len(sys.argv) < 3:
                raise ValueError("batch_stats requires results JSON")
            
            results_json = sys.argv[2]
            results = json.loads(results_json)
            
            stats = researcher.get_batch_statistics(results)
            print(json.dumps(stats, indent=2))
        
        else:
            print(json.dumps({
                'success': False,
                'error': f'Unknown command: {command}'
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