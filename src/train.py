# __define-ocg__ Model Training Module
"""
Model training module for training and evaluating ML models.
"""

import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import joblib
from typing import Dict, Any, Tuple, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

class ModelTrainingError(Exception):
    """Custom exception for model training errors"""
    pass

class ModelTrainer:
    """Handles model training, evaluation, and comparison"""
    
    def __init__(self, model_dir: str = "models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.varOcg = 30
        self.varFiltersCg = "model_training"
        
        # Initialize models
        self.models = {
            'linear_regression': LinearRegression(),
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42)
        }
        
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_score = -np.inf
        
    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and target for training"""
        try:
            logger.info("Preparing features and target")
            
            # Feature columns (excluding date and target)
            feature_columns = [
                'day_of_week', 'month', 'is_weekend', 'total_events',
                'avg_hour', 'std_hour', 'weekend_ratio',
                'rolling_7d_users', 'rolling_7d_events',
                'users_lag_1', 'users_lag_7', 'events_lag_1',
                'users_ma_3', 'users_ma_7', 'users_trend', 'events_trend'
            ]
            
            # Filter available features
            available_features = [col for col in feature_columns if col in df.columns]
            logger.info(f"Using features: {available_features}")
            
            X = df[available_features].copy()
            y = df['daily_active_users']
            
            # Remove rows with NaN values
            mask = ~(X.isnull().any(axis=1) | y.isnull())
            X = X[mask]
            y = y[mask]
            
            logger.info(f"Prepared {len(X)} samples with {len(X.columns)} features")
            return X, y
            
        except Exception as e:
            raise ModelTrainingError(f"Feature preparation failed: {e}")
    
    def train_models(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Train all models and return results"""
        try:
            logger.info("Starting model training")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, shuffle=False
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            results = {}
            
            for name, model in self.models.items():
                logger.info(f"Training {name}")
                
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test_scaled)
                
                # Calculate metrics
                metrics = self.calculate_metrics(y_test, y_pred)
                
                # Cross-validation score
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
                metrics['cv_r2_mean'] = cv_scores.mean()
                metrics['cv_r2_std'] = cv_scores.std()
                
                results[name] = {
                    'model': model,
                    'metrics': metrics,
                    'predictions': y_pred
                }
                
                # Track best model
                if metrics['r2_score'] > self.best_score:
                    self.best_score = metrics['r2_score']
                    self.best_model = model
                    logger.info(f"New best model: {name} with R² = {self.best_score:.4f}")
            
            logger.info("Model training completed")
            return results
            
        except Exception as e:
            raise ModelTrainingError(f"Model training failed: {e}")
    
    def calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate model evaluation metrics"""
        try:
            metrics = {
                'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
                'mae': mean_absolute_error(y_true, y_pred),
                'r2_score': r2_score(y_true, y_pred),
                'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Metric calculation failed: {e}")
            return {}
    
    def save_model(self, model, filename: str) -> bool:
        """Save trained model and scaler"""
        try:
            model_path = self.model_dir / f"{filename}.joblib"
            scaler_path = self.model_dir / f"{filename}_scaler.joblib"
            
            # Save model
            joblib.dump(model, model_path)
            joblib.dump(self.scaler, scaler_path)
            
            logger.info(f"Model saved to {model_path}")
            logger.info(f"Scaler saved to {scaler_path}")
            return True
            
        except Exception as e:
            logger.error(f"Model saving failed: {e}")
            return False
    
    def load_model(self, filename: str):
        """Load trained model and scaler"""
        try:
            model_path = self.model_dir / f"{filename}.joblib"
            scaler_path = self.model_dir / f"{filename}_scaler.joblib"
            
            if not model_path.exists() or not scaler_path.exists():
                raise ModelTrainingError("Model or scaler file not found")
            
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            
            logger.info(f"Model loaded from {model_path}")
            return model, scaler
            
        except Exception as e:
            raise ModelTrainingError(f"Model loading failed: {e}")
    
    def train_and_save(self, df: pd.DataFrame, model_name: str = "best_model") -> Dict[str, Any]:
        """Complete training pipeline with saving"""
        try:
            # Prepare features
            X, y = self.prepare_features(df)
            
            # Train models
            results = self.train_models(X, y)
            
            # Save best model
            if self.best_model:
                self.save_model(self.best_model, model_name)
                
                # Save training results
                results_path = self.model_dir / f"{model_name}_results.json"
                pd.DataFrame(results).to_json(results_path, orient='index')
                
                logger.info(f"Training results saved to {results_path}")
            
            return results
            
        except Exception as e:
            raise ModelTrainingError(f"Training pipeline failed: {e}")
