"""
Model Evaluation Module
Comprehensive evaluation and comparison of trained models
"""

import os
import json
import pandas as pd
import numpy as np
import logging
import pickle
from typing import Dict

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, auc
)

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive evaluator for trained models."""
    
    def __init__(self, models_dir: str = "models", use_mlflow: bool = True):
        self.models_dir = models_dir
        self.use_mlflow = use_mlflow and MLFLOW_AVAILABLE
        self.models = {}
        self.evaluation_results = {}
        
        if self.use_mlflow:
            mlflow.set_tracking_uri("file:./mlruns")
    
    def load_models(self) -> Dict:
        """Load all trained models."""
        logger.info(f"Loading models from {self.models_dir}...")
        
        model_files = [
            'logistic_regression.pkl',
            'random_forest.pkl',
            'gradient_boosting.pkl'
        ]
        
        for model_file in model_files:
            filepath = os.path.join(self.models_dir, model_file)
            if os.path.exists(filepath):
                with open(filepath, 'rb') as f:
                    model_name = model_file.replace('.pkl', '')
                    self.models[model_name] = pickle.load(f)
                logger.info(f"Loaded model: {model_name}")
        
        return self.models
    
    def load_test_data(self, X_path: str, y_path: str):
        """Load test data."""
        logger.info(f"Loading test data from {X_path} and {y_path}")
        X = pd.read_csv(X_path)
        y = pd.read_csv(y_path).iloc[:, 0]
        
        if y.dtype == 'object':
            y = (y == 'Yes').astype(int)
        
        return X, y
    
    def compute_metrics(self, y_true, y_pred, y_pred_proba) -> Dict:
        """Compute evaluation metrics."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_pred_proba) if y_pred_proba is not None else None,
        }
        return metrics
    
    def get_confusion_matrix(self, y_true, y_pred) -> Dict:
        """Get confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        return {
            'true_negatives': int(cm[0, 0]),
            'false_positives': int(cm[0, 1]),
            'false_negatives': int(cm[1, 0]),
            'true_positives': int(cm[1, 1])
        }
    
    def get_classification_report(self, y_true, y_pred) -> Dict:
        """Get detailed classification report."""
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        return report
    
    def evaluate_all_models(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Evaluate all loaded models."""
        logger.info("Evaluating all models...")
        
        for model_name, model in self.models.items():
            logger.info(f"Evaluating {model_name}...")
            
            y_pred = model.predict(X_test)
            try:
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            except:
                y_pred_proba = None
            
            # Compute metrics
            metrics = self.compute_metrics(y_test, y_pred, y_pred_proba)
            
            # Get confusion matrix
            cm = self.get_confusion_matrix(y_test, y_pred)
            
            # Get classification report
            class_report = self.get_classification_report(y_test, y_pred)
            
            self.evaluation_results[model_name] = {
                'metrics': metrics,
                'confusion_matrix': cm,
                'classification_report': class_report
            }
            
            logger.info(f"{model_name} - Accuracy: {metrics['accuracy']:.4f}, "
                       f"F1: {metrics['f1']:.4f}, ROC-AUC: {metrics['roc_auc']:.4f}")
            
            if self.use_mlflow:
                with mlflow.start_run(run_name=f"Evaluation_{model_name}"):
                    for metric_name, metric_value in metrics.items():
                        if metric_value is not None:
                            mlflow.log_metric(metric_name, metric_value)
                    mlflow.log_params({
                        'model': model_name,
                        'true_positives': cm['true_positives'],
                        'false_positives': cm['false_positives']
                    })
        
        return self.evaluation_results
    
    def compare_models(self) -> pd.DataFrame:
        """Compare all models side by side."""
        logger.info("Comparing models...")
        
        comparison_data = []
        for model_name, results in self.evaluation_results.items():
            metrics = results['metrics']
            metrics['model'] = model_name
            comparison_data.append(metrics)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.set_index('model')
        
        logger.info("\nModel Comparison:\n" + str(comparison_df))
        return comparison_df
    
    def generate_report(self, output_path: str = "evaluation_report.json") -> None:
        """Generate evaluation report."""
        logger.info(f"Generating evaluation report to {output_path}...")
        
        report = {}
        for model_name, results in self.evaluation_results.items():
            metrics = results['metrics']
            # Convert None values to strings for JSON serialization
            metrics = {k: (v if v is not None else "N/A") for k, v in metrics.items()}
            
            report[model_name] = {
                'metrics': metrics,
                'confusion_matrix': results['confusion_matrix'],
                'classification_report': results['classification_report']
            }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Report saved to {output_path}")
    
    def save_comparison_report(self, output_path: str = "model_comparison.csv") -> None:
        """Save comparison report as CSV."""
        comparison_df = self.compare_models()
        comparison_df.to_csv(output_path)
        logger.info(f"Comparison report saved to {output_path}")


def evaluation_pipeline(X_test_path: str, y_test_path: str, 
                       models_dir: str = "models") -> None:
    """
    Complete evaluation pipeline.
    
    Args:
        X_test_path: Path to test features
        y_test_path: Path to test target
        models_dir: Directory containing trained models
    """
    logger.info("Starting evaluation pipeline...")
    
    evaluator = ModelEvaluator(models_dir=models_dir, use_mlflow=True)
    
    # Load models
    evaluator.load_models()
    
    # Load test data
    X_test, y_test = evaluator.load_test_data(X_test_path, y_test_path)
    
    # Evaluate all models
    evaluator.evaluate_all_models(X_test, y_test)
    
    # Generate reports
    evaluator.generate_report("evaluation_report.json")
    evaluator.save_comparison_report("model_comparison.csv")
    
    logger.info("Evaluation pipeline completed")


if __name__ == "__main__":
    evaluation_pipeline("data/processed/X_processed.csv", "data/processed/y_processed.csv")
