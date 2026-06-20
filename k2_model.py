import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, learning_curve, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.feature_selection import SelectKBest, f_classif

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import joblib


# 1. Enhanced Data Loader
class ExoplanetDataLoader:
    def __init__(self, filepath):
        self.df = pd.read_csv(filepath, low_memory=False)
        print(f"[INFO] Dataset loaded with shape: {self.df.shape}")

    def explore(self, target_column):
        print(f"\n[INFO] Target column distribution:\n{self.df[target_column].value_counts()}\n")
        print(f"[INFO] Missing values per column:\n{self.df.isnull().sum()[self.df.isnull().sum() > 0].head(10)}\n")
        return self.df


# 2. Enhanced Feature Engineer
class ExoplanetFeatureEngineer:
    def __init__(self, df):
        self.df = df
        self.feature_cols = []

    def create_physics_features(self):
        """Create physically meaningful features - only if they add value"""
        print("[INFO] Analyzing existing features...")
        
        # First, check what we have
        existing_physics_features = {
            'pl_dens': 'pl_dens' in self.df.columns and self.df['pl_dens'].notna().sum() > 0
        }
        
        features_added = []
        
        # Only add density if it's missing or sparse
        if 'pl_bmasse' in self.df.columns and 'pl_rade' in self.df.columns:
            if not existing_physics_features['pl_dens'] or self.df['pl_dens'].isna().sum() > len(self.df) * 0.3:
                self.df['calc_density'] = self.df['pl_bmasse'] / (self.df['pl_rade'] ** 3 + 1e-10)
                features_added.append('calc_density')
        
        # Interaction features that DON'T exist in raw form
        # Mass-to-radius ratio (useful for planet classification)
        if 'pl_bmasse' in self.df.columns and 'pl_rade' in self.df.columns:
            self.df['mass_radius_ratio'] = self.df['pl_bmasse'] / (self.df['pl_rade'] + 1e-10)
            features_added.append('mass_radius_ratio')
        
        # Stellar insolation normalized by stellar temperature (habitability indicator)
        if 'pl_insol' in self.df.columns and 'st_teff' in self.df.columns:
            self.df['normalized_insolation'] = self.df['pl_insol'] / (self.df['st_teff'] / 5778)
            features_added.append('normalized_insolation')
        
        # Orbital period to stellar mass ratio (Kepler's 3rd law indicator)
        if 'pl_orbper' in self.df.columns and 'st_mass' in self.df.columns:
            self.df['period_mass_ratio'] = self.df['pl_orbper'] / (self.df['st_mass'] + 1e-10)
            features_added.append('period_mass_ratio')
        
        # Planet-to-star radius ratio (transit signal strength)
        if 'pl_rade' in self.df.columns and 'st_rad' in self.df.columns:
            self.df['radius_ratio_sq'] = (self.df['pl_rade'] / (self.df['st_rad'] * 109.2)) ** 2  # 109.2 = R_sun/R_earth
            features_added.append('radius_ratio_sq')
        
        # Eccentricity-period indicator (tidal circularization)
        if 'pl_orbeccen' in self.df.columns and 'pl_orbper' in self.df.columns:
            # Short-period planets should be circular; high eccentricity + short period is unusual
            self.df['ecc_period_product'] = self.df['pl_orbeccen'] * np.log10(self.df['pl_orbper'] + 1)
            features_added.append('ecc_period_product')
        
        if features_added:
            print(f"[INFO] Created {len(features_added)} physics-based features: {', '.join(features_added)}")
        else:
            print("[INFO] No additional physics features created - existing features are sufficient")
        
        return self.df

    def select_relevant_features(self):
        """Select features relevant for classification, avoiding data leakage"""
        print("[INFO] Selecting relevant features...")
        
        # Exclude metadata and target-related columns
        exclude_patterns = ['rowid', 'name', 'hostname', 'letter', 'refname', 'flag', 
                           'publication', 'date', 'locale', 'facility', 'telescope',
                           'instrument', 'note', 'campaigns', 'spectype', 'str', 'gaia',
                           'tic_id', 'epic', 'hip', 'hd', 'k2']
        
        relevant_cols = []
        for col in self.df.select_dtypes(include=np.number).columns:
            if not any(pattern in col.lower() for pattern in exclude_patterns):
                relevant_cols.append(col)
        
        self.feature_cols = relevant_cols
        print(f"[INFO] Selected {len(relevant_cols)} potentially relevant features.")
        return self.df[relevant_cols]

    def handle_missing_values(self):
        """Smart missing value imputation"""
        numeric_cols = self.df.select_dtypes(include=np.number).columns
        
        # For each column, fill with median
        for col in numeric_cols:
            if self.df[col].isnull().sum() > 0:
                self.df[col] = self.df[col].fillna(self.df[col].median())
        
        # Remove columns with too many missing values (>70%)
        threshold = 0.7
        cols_to_drop = [col for col in numeric_cols if self.df[col].isnull().sum() / len(self.df) > threshold]
        if cols_to_drop:
            self.df = self.df.drop(columns=cols_to_drop)
            print(f"[INFO] Dropped {len(cols_to_drop)} columns with >{threshold*100}% missing values.")
        
        print("[INFO] Missing values handled.")
        return self.df


# 3. Enhanced Model Trainer
class ExoplanetModelTrainer:
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.models = {}
        self.results = {}
        self.encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.best_model = None

    def prepare_data(self, n_features=50):
        """Prepare data with feature selection"""
        y_encoded = self.encoder.fit_transform(self.y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Feature selection (keep top k features)
        if X_train_scaled.shape[1] > n_features:
            self.feature_selector = SelectKBest(f_classif, k=n_features)
            X_train_scaled = self.feature_selector.fit_transform(X_train_scaled, y_train)
            X_test_scaled = self.feature_selector.transform(X_test_scaled)
            print(f"[INFO] Selected top {n_features} features using ANOVA F-test.")

        return X_train_scaled, X_test_scaled, y_train, y_test

    def check_overfitting_with_cv(self, model, model_name, X_train, y_train):
        """Check for overfitting using cross-validation"""
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        train_scores, val_scores = [], []

        for train_idx, val_idx in skf.split(X_train, y_train):
            X_t, X_val = X_train[train_idx], X_train[val_idx]
            y_t, y_val = y_train[train_idx], y_train[val_idx]

            model.fit(X_t, y_t)
            train_scores.append(accuracy_score(y_t, model.predict(X_t)))
            val_scores.append(accuracy_score(y_val, model.predict(X_val)))

        avg_train = np.mean(train_scores)
        avg_val = np.mean(val_scores)

        print(f"\n[CV] {model_name}")
        print(f"  Avg Train Acc: {avg_train:.4f}")
        print(f"  Avg Val Acc:   {avg_val:.4f}")
        print(f"  Difference:    {abs(avg_train-avg_val):.4f}")
        
        if abs(avg_train - avg_val) > 0.05:
            print("  ⚠️  [WARNING] Potential overfitting detected!")
        else:
            print("  ✓ Model appears well-balanced")

    def plot_learning_curves(self, model, model_name, X_train, y_train):
        """Plot learning curves to diagnose bias/variance"""
        train_sizes, train_scores, val_scores = learning_curve(
            model, X_train, y_train, cv=5, n_jobs=-1, 
            train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy'
        )

        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)

        plt.figure(figsize=(10, 6))
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='orange')
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training score')
        plt.plot(train_sizes, val_mean, 'o-', color='orange', label='Validation score')
        plt.title(f"Learning Curve: {model_name}", fontsize=14, fontweight='bold')
        plt.xlabel("Training Size", fontsize=12)
        plt.ylabel("Accuracy", fontsize=12)
        plt.legend(loc='best')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"learning_curve_{model_name}.png", dpi=150)
        plt.close()
        print(f"[INFO] Learning curve saved: learning_curve_{model_name}.png")

    def evaluate_model(self, model, model_name, X_test, y_test):
        """Comprehensive model evaluation"""
        y_pred = model.predict(X_test)

        print(f"\n{'='*60}")
        print(f"[RESULTS] {model_name}")
        print('='*60)
        print(classification_report(y_test, y_pred, target_names=self.encoder.classes_, digits=4))

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd", cbar_kws={'label': 'Count'},
                    xticklabels=self.encoder.classes_, yticklabels=self.encoder.classes_)
        plt.title(f"Confusion Matrix - {model_name}", fontsize=14, fontweight='bold')
        plt.xlabel("Predicted Label", fontsize=12)
        plt.ylabel("True Label", fontsize=12)
        plt.tight_layout()
        plt.savefig(f"confusion_matrix_{model_name}.png", dpi=150)
        plt.close()
        print(f"[INFO] Confusion matrix saved: confusion_matrix_{model_name}.png")

        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_macro': f1_score(y_test, y_pred, average='macro')
        }

    def train_and_evaluate_all(self):
        """Train and evaluate all models"""
        print("\n" + "="*60)
        print("PREPARING DATA")
        print("="*60)
        X_train, X_test, y_train, y_test = self.prepare_data()

        # Define models with optimized hyperparameters
        self.models = {
            "RandomForest": RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            "XGBoost": XGBClassifier(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=-1
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                num_leaves=31,
                objective="multiclass",
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
        }

        results = []
        for name, model in self.models.items():
            print(f"\n{'='*60}")
            print(f"TRAINING: {name}")
            print('='*60)
            
            # Cross-validation check
            self.check_overfitting_with_cv(model, name, X_train, y_train)
            
            # Train on full training set
            model.fit(X_train, y_train)
            
            # Evaluate
            metrics = self.evaluate_model(model, name, X_test, y_test)
            results.append({
                'Model': name,
                'Test Accuracy': metrics['accuracy'],
                'F1 Score (Macro)': metrics['f1_macro']
            })

        # Summary
        results_df = pd.DataFrame(results).sort_values('Test Accuracy', ascending=False)
        print("\n" + "="*60)
        print("FINAL TEST RESULTS")
        print("="*60)
        print(results_df.to_string(index=False))
        print("="*60)

        # Best model
        best_model_name = results_df.iloc[0]['Model']
        best_accuracy = results_df.iloc[0]['Test Accuracy']
        print(f"\n🏆 Best Model: {best_model_name} (Accuracy: {best_accuracy:.4f})")
        
        self.best_model = self.models[best_model_name]
        self.plot_learning_curves(self.best_model, best_model_name, X_train, y_train)
        
        # Save best model
        joblib.dump(self.best_model, f'best_model_{best_model_name}.pkl')
        joblib.dump(self.scaler, 'scaler.pkl')
        joblib.dump(self.encoder, 'encoder.pkl')
        if self.feature_selector:
            joblib.dump(self.feature_selector, 'feature_selector.pkl')
        print(f"\n[INFO] Best model and preprocessors saved!")

        return results_df


# 4. Execution Flow
if __name__ == "__main__":
    print("\n" + "="*60)
    print("EXOPLANET CLASSIFICATION PIPELINE")
    print("="*60 + "\n")
    
    FILEPATH = "K2.csv"
    TARGET_COLUMN = "disposition"

    # Load & Explore
    print("[STEP 1] Loading Data...")
    loader = ExoplanetDataLoader(FILEPATH)
    df = loader.explore(TARGET_COLUMN)

    # Feature Engineering
    print("\n[STEP 2] Feature Engineering...")
    engineer = ExoplanetFeatureEngineer(df)
    df = engineer.create_physics_features()
    df = engineer.handle_missing_values()

    # Prepare final dataset
    print("\n[STEP 3] Preparing Dataset...")
    df = df.dropna(subset=[TARGET_COLUMN])
    feature_df = engineer.select_relevant_features()
    X = feature_df
    y = df[TARGET_COLUMN]
    
    print(f"[INFO] Final dataset shape: {X.shape}")
    print(f"[INFO] Number of features: {X.shape[1]}")
    print(f"[INFO] Number of samples: {X.shape[0]}")

    # Train Models
    print("\n[STEP 4] Training Models...")
    trainer = ExoplanetModelTrainer(X, y)
    results = trainer.train_and_evaluate_all()
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print("="*60)