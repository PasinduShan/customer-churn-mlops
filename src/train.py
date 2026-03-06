"""
Model Training Module
Trains multiple machine learning models for churn prediction
"""

import os
import pandas as pd
import numpy as np
import logging
import pickle
from typing import Dict, Tuple

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Trainer for customer churn prediction models."""
    
    def __init__(self, use_mlflow: bool = True):
        self.use_mlflow = use_mlflow and MLFLOW_AVAILABLE
        self.models = {}
        self.metrics = {}
        
        if self.use_mlflow:
            mlflow.set_tracking_uri("file:./mlruns")
    
    def load_data(self, X_path: str, y_path: str) -> Tuple[pd.DataFrame, pd.Series]:
        """Load preprocessed data."""
        logger.info(f"Loading data from {X_path} and {y_path}")
        X = pd.read_csv(X_path)
        y = pd.read_csv(y_path).iloc[:, 0]
        
        # Ensure y is binary (0, 1)
        if y.dtype == 'object':
            y = (y == 'Yes').astype(int)
        
        logger.info(f"Data loaded: X shape {X.shape}, y shape {y.shape}")
        return X, y
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, 
                   test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """Split data into train and test sets."""
        logger.info(f"Splitting data with test_size={test_size}")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        return X_train, X_test, y_train, y_test
    
    def train_logistic_regression(self, X_train: pd.DataFrame, 
                                  y_train: pd.Series) -> LogisticRegression:
        """Train Logistic Regression model."""
        logger.info("Training Logistic Regression...")
        
        if self.use_mlflow:
            with mlflow.start_run(run_name="LogisticRegression"):
                mlflow.log_param("model_type", "LogisticRegression")
        
        model = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        
        logger.info("Logistic Regression training completed")
        return model
    
    def train_random_forest(self, X_train: pd.DataFrame, 
                           y_train: pd.Series) -> RandomForestClassifier:
        """Train Random Forest model."""
        logger.info("Training Random Forest...")
        
        if self.use_mlflow:
            with mlflow.start_run(run_name="RandomForest"):
                mlflow.log_param("model_type", "RandomForest")
                mlflow.log_param("n_estimators", 100)
        
        model = RandomForestClassifier(
            n_estimators=100, 
            max_depth=15, 
            random_state=42, 
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        logger.info("Random Forest training completed")
        return model
    
    def train_gradient_boosting(self, X_train: pd.DataFrame, 
                               y_train: pd.Series) -> GradientBoostingClassifier:
        """Train Gradient Boosting model."""
        logger.info("Training Gradient Boosting...")
        
        if self.use_mlflow:
            with mlflow.start_run(run_name="GradientBoosting"):
                mlflow.log_param("model_type", "GradientBoosting")
                mlflow.log_param("n_estimators", 100)
        
        model = GradientBoostingClassifier(
            n_estimators=100, 
            max_depth=5, 
            learning_rate=0.1, 
            random_state=42
        )
        model.fit(X_train, y_train)
        
        logger.info("Gradient Boosting training completed")
        return model
    
    def evaluate_model(self, model, X_test: pd.DataFrame, 
                      y_test: pd.Series, model_name: str) -> Dict:
        """Evaluate model performance."""
        logger.info(f"Evaluating {model_name}...")
        
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        logger.info(f"{model_name} Metrics: {metrics}")
        
        if self.use_mlflow:
            with mlflow.start_run(run_name=model_name):
                for metric_name, metric_value in metrics.items():
                    mlflow.log_metric(metric_name, metric_value)
        
        return metrics
    
    def train_all_models(self, X_train: pd.DataFrame, X_test: pd.DataFrame,
                        y_train: pd.Series, y_test: pd.Series) -> Dict:
        """Train and evaluate all models."""
        logger.info("Training all models...")
        
        # Train models
        self.models['logistic_regression'] = self.train_logistic_regression(X_train, y_train)
        self.models['random_forest'] = self.train_random_forest(X_train, y_train)
        self.models['gradient_boosting'] = self.train_gradient_boosting(X_train, y_train)
        
        # Evaluate models
        for model_name, model in self.models.items():
            self.metrics[model_name] = self.evaluate_model(model, X_test, y_test, model_name)
        
        logger.info("All models training and evaluation completed")
        return self.metrics
    
    def save_models(self, output_dir: str = "models") -> None:
        """Save trained models."""
        os.makedirs(output_dir, exist_ok=True)
        
        for model_name, model in self.models.items():
            filepath = os.path.join(output_dir, f"{model_name}.pkl")
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
            logger.info(f"Model {model_name} saved to {filepath}")
    
    def get_best_model(self) -> Tuple[str, object]:
        """Get the best model based on F1 score."""
        best_model_name = max(self.metrics, key=lambda x: self.metrics[x]['f1'])
        best_model = self.models[best_model_name]
        
        logger.info(f"Best model: {best_model_name} with F1={self.metrics[best_model_name]['f1']:.4f}")
        return best_model_name, best_model


def training_pipeline(X_path: str, y_path: str, output_dir: str = "models") -> None:
    """
    Complete training pipeline.
    
    Args:
        X_path: Path to features CSV
        y_path: Path to target CSV
        output_dir: Output directory for models
    """
    trainer = ModelTrainer(use_mlflow=True)
    
    # Load data
    X, y = trainer.load_data(X_path, y_path)
    
    # Split data
    X_train, X_test, y_train, y_test = trainer.split_data(X, y)
    
    # Train and evaluate models
    metrics = trainer.train_all_models(X_train, X_test, y_train, y_test)
    
    # Save models
    trainer.save_models(output_dir)
    
    # Get best model
    best_model_name, best_model = trainer.get_best_model()
    
    logger.info(f"Training pipeline completed. Best model: {best_model_name}")


if __name__ == "__main__":
    training_pipeline("data/processed/X_processed.csv", "data/processed/y_processed.csv")
