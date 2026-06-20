import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import pandas as pd
import numpy as np
import glob
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.impute import KNNImputer
from sklearn.metrics import f1_score
import tensorflow as tf
from tensorflow import keras
from keras.utils import Sequence
from keras.layers import *
from keras.models import Model
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, LearningRateScheduler
from keras import backend as K
from keras.metrics import Precision, Recall, AUC
from keras.regularizers import l2
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import cv2
import os
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Additional imports needed for the code
import xgboost as xgb
import lightgbm as lgb
from imblearn.combine import SMOTETomek
import joblib

np.random.seed(42)
tf.random.set_seed(42)

class ImprovedKeplerDetector:
    def __init__(self, model_name="kepler_ensemble"):
        self.model_name = model_name
        self.nn_model = None
        self.xgb_model = None
        self.lgb_model = None
        self.scaler = StandardScaler()
        self.imputer = KNNImputer(n_neighbors=5)
        self.feature_columns = []
        self.history = None
        self.optimal_threshold = 0.5
        
    def load_and_preprocess_data(self, csv_path="Kepler.csv"):
        """Load and preprocess Kepler data with enhanced feature engineering"""
        print("Loading Kepler dataset...")
        df = pd.read_csv(csv_path)
        print(f"Dataset shape: {df.shape}")
        
        print("\nDataset info:")
        print(f"Unique KOI dispositions: {df['koi_disposition'].value_counts()}")
        
        df['is_planet'] = df['koi_disposition'].apply(
            lambda x: 1 if x in ['CONFIRMED', 'CANDIDATE'] else 0
        )
        
        print(f"\nTarget distribution:")
        print(df['is_planet'].value_counts())
        
        # Enhanced feature engineering - more features
        feature_columns = [
            'koi_period', 'koi_prad', 'koi_sma', 'koi_incl', 
            'koi_teq', 'koi_insol', 'koi_duration', 'koi_depth',
            'koi_ror', 'koi_impact', 'koi_dor',
            'koi_model_snr', 'koi_num_transits', 'koi_max_mult_ev',
            'koi_steff', 'koi_slogg', 'koi_smet', 'koi_srad', 
            'koi_smass', 'koi_kepmag',
            'koi_bin_oedp_sig'
        ]
        
        good_features = []
        for col in feature_columns:
            if col in df.columns and df[col].notna().sum() / len(df) > 0.2:  # Lowered threshold
                good_features.append(col)
        
        print(f"\nUsing {len(good_features)} features with >20% data coverage")
        
        # More lenient threshold - keep more rows
        feature_threshold = int(0.5 * len(good_features))  # Lowered from 0.6 to 0.5
        valid_mask = (
            df['koi_disposition'].notna() & 
            (df[good_features].notna().sum(axis=1) >= feature_threshold)
        )
        
        valid_data = df[valid_mask].copy()
        print(f"Rows with sufficient data: {len(valid_data)} ({100*len(valid_data)/len(df):.1f}% of original)")
        
        if len(good_features) > 0:
            imputed_features = self.imputer.fit_transform(valid_data[good_features])
            valid_data[good_features] = imputed_features
            print("Applied KNN imputation")
        
        # Enhanced feature engineering - more interaction terms
        if 'koi_prad' in good_features and 'koi_srad' in good_features:
            valid_data['radius_ratio'] = valid_data['koi_prad'] / valid_data['koi_srad']
            good_features.append('radius_ratio')
        
        if 'koi_depth' in good_features and 'koi_duration' in good_features:
            valid_data['signal_strength'] = valid_data['koi_depth'] * valid_data['koi_duration']
            good_features.append('signal_strength')
        
        if 'koi_insol' in good_features:
            valid_data['log_insol'] = np.log10(valid_data['koi_insol'] + 1)
            good_features.append('log_insol')
        
        if 'koi_period' in good_features:
            valid_data['log_period'] = np.log10(valid_data['koi_period'] + 1)
            good_features.append('log_period')
        
        if 'koi_model_snr' in good_features and 'koi_num_transits' in good_features:
            valid_data['snr_per_transit'] = valid_data['koi_model_snr'] / (valid_data['koi_num_transits'] + 1)
            good_features.append('snr_per_transit')
        
        if 'koi_prad' in good_features and 'koi_teq' in good_features:
            valid_data['habitability_metric'] = valid_data['koi_prad'] * np.exp(-np.abs(valid_data['koi_teq'] - 288) / 100)
            good_features.append('habitability_metric')
        
        print(f"Total features after engineering: {len(good_features)}")
        
        self.feature_columns = good_features
        X = valid_data[self.feature_columns].values
        y = valid_data['is_planet'].values

        return X, y, valid_data
    
    def create_enhanced_nn(self, input_shape):
        """Enhanced neural network architecture"""
        inputs = Input(shape=input_shape, name='input_features')
        
        # Deeper architecture
        x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(inputs)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)
        
        x = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        
        x = Dense(64, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        
        x = Dense(32, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.1)(x)
        
        outputs = Dense(1, activation='sigmoid', name='output')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        optimizer = Adam(learning_rate=0.001)
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', 
                    Precision(name='precision'), 
                    Recall(name='recall'), 
                    AUC(name='auc')]
        )
        
        return model
    
    def train_ensemble_with_cv(self, X, y, n_folds=5, epochs=100, batch_size=32):
        """Train ensemble with cross-validation"""
        print("\n" + "="*60)
        print("TRAINING ENSEMBLE MODEL WITH CROSS-VALIDATION")
        print("="*60)
        
        X_scaled = self.scaler.fit_transform(X)
        
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        cv_scores = {
            'xgb_auc': [], 'lgb_auc': [], 'nn_auc': [], 'ensemble_auc': [],
            'xgb_f1': [], 'lgb_f1': [], 'nn_f1': [], 'ensemble_f1': []
        }
        
        fold_num = 1
        for train_idx, val_idx in skf.split(X_scaled, y):
            print(f"\n{'='*60}")
            print(f"Fold {fold_num}/{n_folds}")
            print(f"{'='*60}")
            
            X_train_fold, X_val_fold = X_scaled[train_idx], X_scaled[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Apply SMOTE + Tomek Links
            smote_tomek = SMOTETomek(random_state=42)
            X_train_resampled, y_train_resampled = smote_tomek.fit_resample(X_train_fold, y_train_fold)
            print(f"After SMOTE-Tomek: {len(X_train_resampled)} samples")
            
            # Train XGBoost with more estimators
            print("\nTraining XGBoost...")
            xgb_fold = xgb.XGBClassifier(
                n_estimators=500,  # Increased
                max_depth=7,  # Slightly deeper
                learning_rate=0.03,  # Lower learning rate
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=1.0,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                eval_metric='logloss'
            )
            xgb_fold.fit(X_train_resampled, y_train_resampled, verbose=False)
            xgb_proba = xgb_fold.predict_proba(X_val_fold)[:, 1]
            xgb_pred = (xgb_proba > 0.5).astype(int)
            
            # Train LightGBM with more estimators
            print("Training LightGBM...")
            lgb_fold = lgb.LGBMClassifier(
                n_estimators=500,  # Increased
                max_depth=7,  # Slightly deeper
                learning_rate=0.03,  # Lower learning rate
                num_leaves=40,  # More leaves
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbose=-1
            )
            lgb_fold.fit(X_train_resampled, y_train_resampled)
            lgb_proba = lgb_fold.predict_proba(X_val_fold)[:, 1]
            lgb_pred = (lgb_proba > 0.5).astype(int)
            
            # Train Neural Network
            print("Training Neural Network...")
            nn_fold = self.create_enhanced_nn(input_shape=(X_scaled.shape[1],))
            
            callbacks_list = [
                EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=0),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-7, verbose=0)
            ]
            
            class_weight_dict = {0: 1.0, 1: 2.0}
            
            nn_fold.fit(
                X_train_resampled, y_train_resampled,
                validation_data=(X_val_fold, y_val_fold),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks_list,
                class_weight=class_weight_dict,
                verbose=0
            )
            
            nn_proba = nn_fold.predict(X_val_fold, verbose=0).flatten()
            nn_pred = (nn_proba > 0.5).astype(int)
            
            # Ensemble predictions (weighted average)
            ensemble_proba = 0.35 * xgb_proba + 0.35 * lgb_proba + 0.30 * nn_proba  # More weight to NN
            ensemble_pred = (ensemble_proba > 0.5).astype(int)
            
            # Calculate metrics
            cv_scores['xgb_auc'].append(roc_auc_score(y_val_fold, xgb_proba))
            cv_scores['lgb_auc'].append(roc_auc_score(y_val_fold, lgb_proba))
            cv_scores['nn_auc'].append(roc_auc_score(y_val_fold, nn_proba))
            cv_scores['ensemble_auc'].append(roc_auc_score(y_val_fold, ensemble_proba))
            
            cv_scores['xgb_f1'].append(f1_score(y_val_fold, xgb_pred))
            cv_scores['lgb_f1'].append(f1_score(y_val_fold, lgb_pred))
            cv_scores['nn_f1'].append(f1_score(y_val_fold, nn_pred))
            cv_scores['ensemble_f1'].append(f1_score(y_val_fold, ensemble_pred))
            
            print(f"\nFold {fold_num} Results:")
            print(f"XGBoost   - AUC: {cv_scores['xgb_auc'][-1]:.4f}, F1: {cv_scores['xgb_f1'][-1]:.4f}")
            print(f"LightGBM  - AUC: {cv_scores['lgb_auc'][-1]:.4f}, F1: {cv_scores['lgb_f1'][-1]:.4f}")
            print(f"Neural Net- AUC: {cv_scores['nn_auc'][-1]:.4f}, F1: {cv_scores['nn_f1'][-1]:.4f}")
            print(f"Ensemble  - AUC: {cv_scores['ensemble_auc'][-1]:.4f}, F1: {cv_scores['ensemble_f1'][-1]:.4f}")
            
            fold_num += 1
        
        print(f"\n{'='*60}")
        print("CROSS-VALIDATION SUMMARY")
        print(f"{'='*60}")
        for metric, scores in cv_scores.items():
            print(f"{metric.upper()}: {np.mean(scores):.4f} (+/- {np.std(scores)*2:.4f})")
        
        # Train final models on full dataset
        print(f"\n{'='*60}")
        print("TRAINING FINAL MODELS ON FULL DATASET")
        print(f"{'='*60}")
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled, y, test_size=0.15, random_state=42, stratify=y  # Smaller validation set
        )
        
        # Apply SMOTE-Tomek
        smote_tomek = SMOTETomek(random_state=42)
        X_train_resampled, y_train_resampled = smote_tomek.fit_resample(X_train, y_train)
        print(f"Training samples after SMOTE-Tomek: {len(X_train_resampled)}")
        print(f"Validation samples: {len(X_val)}")
        
        # Final XGBoost
        print("\nTraining final XGBoost...")
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=1.0,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            eval_metric='logloss'
        )
        self.xgb_model.fit(X_train_resampled, y_train_resampled, verbose=False)
        
        # Final LightGBM
        print("Training final LightGBM...")
        self.lgb_model = lgb.LGBMClassifier(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.03,
            num_leaves=40,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1
        )
        self.lgb_model.fit(X_train_resampled, y_train_resampled)
        
        # Final Neural Network
        print("Training final Neural Network...")
        self.nn_model = self.create_enhanced_nn(input_shape=(X_scaled.shape[1],))
        
        callbacks_list = [
            EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=12, min_lr=1e-7, verbose=1),
            ModelCheckpoint(f'{self.model_name}_best.h5', monitor='val_auc', save_best_only=True, mode='max', verbose=1)
        ]
        
        class_weight_dict = {0: 1.0, 1: 2.0}
        
        self.history = self.nn_model.fit(
            X_train_resampled, y_train_resampled,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks_list,
            class_weight=class_weight_dict,
            verbose=1
        )
        
        # Optimize ensemble threshold
        xgb_val_proba = self.xgb_model.predict_proba(X_val)[:, 1]
        lgb_val_proba = self.lgb_model.predict_proba(X_val)[:, 1]
        nn_val_proba = self.nn_model.predict(X_val, verbose=0).flatten()
        ensemble_val_proba = 0.35 * xgb_val_proba + 0.35 * lgb_val_proba + 0.30 * nn_val_proba
        
        thresholds = np.arange(0.3, 0.7, 0.02)
        best_f1 = 0
        for threshold in thresholds:
            pred = (ensemble_val_proba > threshold).astype(int)
            f1 = f1_score(y_val, pred)
            if f1 > best_f1:
                best_f1 = f1
                self.optimal_threshold = threshold
        
        print(f"\nOptimal ensemble threshold: {self.optimal_threshold:.3f} (F1: {best_f1:.4f})")
        
        return cv_scores
    
    def evaluate_ensemble(self, X_test, y_test):
        """Evaluate ensemble on test set"""
        print("\n" + "="*60)
        print("EVALUATING ENSEMBLE ON TEST SET")
        print("="*60)
        
        X_test_scaled = self.scaler.transform(X_test)
        
        xgb_proba = self.xgb_model.predict_proba(X_test_scaled)[:, 1]
        lgb_proba = self.lgb_model.predict_proba(X_test_scaled)[:, 1]
        nn_proba = self.nn_model.predict(X_test_scaled, verbose=0).flatten()
        
        ensemble_proba = 0.35 * xgb_proba + 0.35 * lgb_proba + 0.30 * nn_proba
        ensemble_pred = (ensemble_proba > self.optimal_threshold).astype(int)
        
        xgb_pred = (xgb_proba > 0.5).astype(int)
        lgb_pred = (lgb_proba > 0.5).astype(int)
        nn_pred = (nn_proba > 0.5).astype(int)
        
        print("\nIndividual Model Performance:")
        print(f"XGBoost   - AUC: {roc_auc_score(y_test, xgb_proba):.4f}, F1: {f1_score(y_test, xgb_pred):.4f}")
        print(f"LightGBM  - AUC: {roc_auc_score(y_test, lgb_proba):.4f}, F1: {f1_score(y_test, lgb_pred):.4f}")
        print(f"Neural Net- AUC: {roc_auc_score(y_test, nn_proba):.4f}, F1: {f1_score(y_test, nn_pred):.4f}")
        
        print(f"\nEnsemble Performance:")
        print(f"AUC: {roc_auc_score(y_test, ensemble_proba):.4f}")
        print(f"F1:  {f1_score(y_test, ensemble_pred):.4f}")
        
        print("\nEnsemble Classification Report:")
        print(classification_report(y_test, ensemble_pred, target_names=['Non-Planet', 'Exoplanet']))
        
        cm = confusion_matrix(y_test, ensemble_pred)
        print("\nConfusion Matrix:")
        print(cm)
        
        # Calculate additional metrics
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp)
        sensitivity = tp / (tp + fn)
        print(f"\nAdditional Metrics:")
        print(f"Sensitivity (Recall): {sensitivity:.4f}")
        print(f"Specificity: {specificity:.4f}")
        
        return {
            'ensemble_auc': roc_auc_score(y_test, ensemble_proba),
            'ensemble_f1': f1_score(y_test, ensemble_pred),
            'predictions': ensemble_pred,
            'probabilities': ensemble_proba
        }
    
    def plot_feature_importance(self):
        """Plot feature importance from XGBoost"""
        importance = self.xgb_model.feature_importances_
        indices = np.argsort(importance)[-20:]  # Top 20
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(indices)), importance[indices], color='steelblue')
        plt.yticks(range(len(indices)), [self.feature_columns[i] for i in indices])
        plt.xlabel('Feature Importance', fontsize=12)
        plt.title('Top 20 Most Important Features - XGBoost', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.model_name}_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        print(f"\nFeature importance plot saved as '{self.model_name}_feature_importance.png'")
    
    # At the end of kepler_model.py, update the save_ensemble method:

    def save_ensemble(self, filepath=None):
        """Save all models and preprocessing objects"""
        if filepath is None:
            filepath = self.model_name
        
        # Save neural network
        self.nn_model.save(f'{filepath}_nn.h5')
        
        # Save ensemble components with ALL required objects
        joblib.dump({
            'xgb_model': self.xgb_model,
            'lgb_model': self.lgb_model,
            'scaler': self.scaler,
            'imputer': self.imputer,  # ← Already there
            'feature_columns': self.feature_columns,
            'optimal_threshold': self.optimal_threshold,
            'ensemble_weights': {'xgb': 0.35, 'lgb': 0.35, 'nn': 0.30}  # ← ADD THIS LINE
        }, f'{filepath}_ensemble.pkl')
        
        print(f"\nModels saved:")
        print(f"- {filepath}_nn.h5")
        print(f"- {filepath}_ensemble.pkl")

if __name__ == "__main__":
    print("="*60)
    print("IMPROVED KEPLER EXOPLANET DETECTOR WITH ENSEMBLE")
    print("NASA Space Apps Challenge 2025")
    print("="*60)
    
    detector = ImprovedKeplerDetector()
    
    X, y, df_clean = detector.load_and_preprocess_data("Kepler.csv")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y  # 15% test instead of 20%
    )
    
    print(f"\nData split:")
    print(f"Training: {X_train.shape} ({100*len(X_train)/len(X):.1f}% of data)")
    print(f"Testing: {X_test.shape} ({100*len(X_test)/len(X):.1f}% of data)")
    
    cv_scores = detector.train_ensemble_with_cv(X_train, y_train, epochs=80, batch_size=32)
    
    results = detector.evaluate_ensemble(X_test, y_test)
    
    detector.plot_feature_importance()
    
    detector.save_ensemble("kepler_improved_ensemble")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Final Ensemble Test Performance:")
    print(f"- AUC Score: {results['ensemble_auc']:.4f}")
    print(f"- F1 Score: {results['ensemble_f1']:.4f}")
    print(f"- Optimal Threshold: {detector.optimal_threshold:.3f}")