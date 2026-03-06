"""
Unit tests for the MLOps project
Run with: pytest tests/
"""

import pytest
import tempfile
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_ingestion import load_dataset, validate_dataset
from src.preprocessing import DataPreprocessor
from src.train import ModelTrainer
from src.evaluate import ModelEvaluator


class TestDataIngestion:
    """Test data ingestion module."""
    
    def test_validate_dataset_with_valid_data(self):
        """Test validation with valid data."""
        # Create sample data
        data = {
            'customerID': ['1', '2', '3'],
            'Churn': ['Yes', 'No', 'Yes'],
            'tenure': [1, 20, 50],
            'MonthlyCharges': [29.85, 56.95, 65.0],
            'TotalCharges': [29.85, 1138.9, 3250.0]
        }
        df = pd.DataFrame(data)
        
        # Test validation
        assert validate_dataset(df) == True
    
    def test_validate_dataset_with_empty_data(self):
        """Test validation with empty data."""
        df = pd.DataFrame()
        assert validate_dataset(df) == False


class TestPreprocessing:
    """Test preprocessing module."""
    
    def test_preprocessor_initialization(self):
        """Test preprocessor initialization."""
        preprocessor = DataPreprocessor()
        assert preprocessor.scaler is not None
        assert len(preprocessor.label_encoders) == 0
    
    def test_handle_missing_values(self):
        """Test missing value handling."""
        preprocessor = DataPreprocessor()
        
        # Create data with missing values
        data = {
            'tenure': [1, 2, 3],
            'MonthlyCharges': [29.85, 56.95, 65.0],
            'TotalCharges': ['29.85', '1138.9', '']
        }
        df = pd.DataFrame(data)
        
        # Ensure categorical columns for encoding test
        df['category'] = ['A', 'B', 'C']
        
        # Handle missing values
        df_clean = preprocessor.handle_missing_values(df)
        assert not df_clean.isnull().any().any()


class TestTraining:
    """Test training module."""
    
    def test_model_trainer_initialization(self):
        """Test model trainer initialization."""
        trainer = ModelTrainer(use_mlflow=False)
        assert len(trainer.models) == 0
        assert len(trainer.metrics) == 0
    
    def test_split_data(self):
        """Test data splitting."""
        trainer = ModelTrainer(use_mlflow=False)
        
        # Create sample data
        X = pd.DataFrame(np.random.rand(100, 5))
        y = pd.Series(np.random.randint(0, 2, 100))
        
        X_train, X_test, y_train, y_test = trainer.split_data(X, y)
        
        assert len(X_train) == 80
        assert len(X_test) == 20


class TestEvaluation:
    """Test evaluation module."""
    
    def test_model_evaluator_initialization(self):
        """Test evaluator initialization."""
        evaluator = ModelEvaluator(use_mlflow=False)
        assert len(evaluator.models) == 0
        assert len(evaluator.evaluation_results) == 0


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    n_samples = 100
    X = pd.DataFrame({
        'feature_1': np.random.rand(n_samples),
        'feature_2': np.random.rand(n_samples),
        'feature_3': np.random.rand(n_samples),
    })
    y = pd.Series(np.random.randint(0, 2, n_samples))
    return X, y


def test_training_pipeline(sample_data):
    """Test complete training pipeline."""
    X, y = sample_data
    
    trainer = ModelTrainer(use_mlflow=False)
    X_train, X_test, y_train, y_test = trainer.split_data(X, y)
    
    # Train logistic regression
    model = trainer.train_logistic_regression(X_train, y_train)
    
    # Make predictions
    predictions = model.predict(X_test)
    assert len(predictions) == len(X_test)
    assert set(predictions) <= {0, 1}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
