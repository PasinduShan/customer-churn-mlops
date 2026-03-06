"""
Integration tests for the complete pipeline
Run with: pytest tests/test_integration.py
"""

import pytest
import tempfile
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_ingestion import load_dataset, validate_dataset, save_raw_data
from src.preprocessing import DataPreprocessor, preprocess_pipeline
from src.train import ModelTrainer, training_pipeline


class TestIntegration:
    """Integration tests for the complete pipeline."""
    
    def test_data_pipeline(self, tmp_path):
        """Test data ingestion and preprocessing pipeline."""
        # Create sample data
        data = {
            'customerID': [f'ID{i}' for i in range(100)],
            'Churn': np.random.choice(['Yes', 'No'], 100),
            'tenure': np.random.randint(1, 73, 100),
            'MonthlyCharges': np.random.uniform(20, 120, 100),
            'TotalCharges': np.random.uniform(100, 8000, 100),
            'InternetService': np.random.choice(['Fiber', 'DSL', 'None'], 100),
            'OnlineSecurity': np.random.choice(['Yes', 'No'], 100),
        }
        df = pd.DataFrame(data)
        
        # Test validation
        assert validate_dataset(df) == True
        
        # Test preprocessing
        preprocessor = DataPreprocessor()
        X, y = preprocessor.fit_and_transform(df)
        
        assert X.shape[0] == df.shape[0]
        assert y.shape[0] == df.shape[0]
        assert X.shape[1] > 0  # Features created
    
    def test_training_pipeline_end_to_end(self, tmp_path):
        """Test complete training pipeline."""
        # Create sample data
        n_samples = 200
        X = pd.DataFrame({
            f'feature_{i}': np.random.randn(n_samples) 
            for i in range(10)
        })
        y = pd.Series(np.random.choice([0, 1], n_samples))
        
        # Save data
        X_path = tmp_path / "X.csv"
        y_path = tmp_path / "y.csv"
        X.to_csv(X_path, index=False)
        y.to_csv(y_path, index=False)
        
        # Test training
        trainer = ModelTrainer(use_mlflow=False)
        X_loaded = pd.read_csv(X_path)
        y_loaded = pd.read_csv(y_path).iloc[:, 0]
        
        X_train, X_test, y_train, y_test = trainer.split_data(X_loaded, y_loaded)
        
        # Train models
        models_trained = []
        
        model_lr = trainer.train_logistic_regression(X_train, y_train)
        models_trained.append(('lr', model_lr))
        
        model_rf = trainer.train_random_forest(X_train, y_train)
        models_trained.append(('rf', model_rf))
        
        model_gb = trainer.train_gradient_boosting(X_train, y_train)
        models_trained.append(('gb', model_gb))
        
        assert len(models_trained) == 3
        
        # Evaluate all models
        for name, model in models_trained:
            y_pred = model.predict(X_test)
            assert len(y_pred) == len(X_test)
            assert all(p in [0, 1] for p in y_pred)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
