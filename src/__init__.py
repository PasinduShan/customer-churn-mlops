"""
Customer Churn MLOps - Source Package
"""

__version__ = "1.0.0"
__author__ = "MLOps Team"
__email__ = "mlops@example.com"

from src.data_ingestion import load_dataset, validate_dataset
from src.preprocessing import DataPreprocessor, preprocess_pipeline
from src.train import ModelTrainer, training_pipeline
from src.evaluate import ModelEvaluator, evaluation_pipeline

__all__ = [
    "load_dataset",
    "validate_dataset",
    "DataPreprocessor",
    "preprocess_pipeline",
    "ModelTrainer",
    "training_pipeline",
    "ModelEvaluator",
    "evaluation_pipeline",
]
