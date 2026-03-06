"""
Data Preprocessing Module
Handles data cleaning, encoding, and scaling
"""

import os
import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
from typing import Tuple, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocessing pipeline for customer churn data."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load raw dataset."""
        logger.info(f"Loading data from {filepath}")
        return pd.read_csv(filepath)
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset."""
        logger.info("Handling missing values...")
        
        # For TotalCharges, convert to numeric and handle errors
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        
        # Fill missing TotalCharges with 0
        df['TotalCharges'].fillna(0, inplace=True)
        
        # Drop rows with any remaining null values
        initial_rows = len(df)
        df = df.dropna()
        logger.info(f"Dropped {initial_rows - len(df)} rows with missing values")
        
        return df
    
    def encode_categorical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical variables."""
        logger.info("Encoding categorical variables...")
        
        df_encoded = df.copy()
        categorical_cols = df_encoded.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col == 'customerID':
                # Drop customerID as it's not a feature
                df_encoded = df_encoded.drop(col, axis=1)
                continue
            
            if fit:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    df_encoded[col] = self.label_encoders[col].transform(
                        df_encoded[col].astype(str)
                    )
        
        logger.info(f"Encoded {len(categorical_cols)} categorical columns")
        return df_encoded
    
    def scale_numeric_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale numeric features."""
        logger.info("Scaling numeric features...")
        
        df_scaled = df.copy()
        numeric_cols = df_scaled.select_dtypes(include=['number']).columns.tolist()
        
        # Remove target variable from scaling if present
        if 'Churn' in numeric_cols:
            numeric_cols.remove('Churn')
        
        if fit:
            df_scaled[numeric_cols] = self.scaler.fit_transform(df_scaled[numeric_cols])
        else:
            df_scaled[numeric_cols] = self.scaler.transform(df_scaled[numeric_cols])
        
        logger.info(f"Scaled {len(numeric_cols)} numeric features")
        return df_scaled
    
    def prepare_features_and_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Separate features and target variable."""
        logger.info("Preparing features and target...")
        
        X = df.drop('Churn', axis=1)
        y = df['Churn']
        
        self.feature_names = X.columns.tolist()
        logger.info(f"Features shape: {X.shape}, Target shape: {y.shape}")
        
        return X, y
    
    def fit_and_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Fit and transform the entire pipeline."""
        logger.info("Fitting and transforming data...")
        
        df = self.handle_missing_values(df)
        df = self.encode_categorical(df, fit=True)
        df = self.scale_numeric_features(df, fit=True)
        X, y = self.prepare_features_and_target(df)
        
        logger.info("Data preprocessing completed")
        return X, y
    
    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Transform data using fitted pipeline."""
        logger.info("Transforming data...")
        
        df = self.handle_missing_values(df)
        df = self.encode_categorical(df, fit=False)
        df = self.scale_numeric_features(df, fit=False)
        X, y = self.prepare_features_and_target(df)
        
        return X, y
    
    def save_preprocessor(self, filepath: str = "models/preprocessor.pkl") -> None:
        """Save preprocessor components."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'label_encoders': self.label_encoders,
                'feature_names': self.feature_names
            }, f)
        logger.info(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath: str = "models/preprocessor.pkl") -> None:
        """Load preprocessor components."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.scaler = data['scaler']
            self.label_encoders = data['label_encoders']
            self.feature_names = data['feature_names']
        logger.info(f"Preprocessor loaded from {filepath}")


def preprocess_pipeline(input_path: str, output_dir: str = "data/processed") -> None:
    """
    Complete preprocessing pipeline.
    
    Args:
        input_path: Path to raw data
        output_dir: Output directory for processed data
    """
    preprocessor = DataPreprocessor()
    
    # Load data
    df = preprocessor.load_data(input_path)
    
    # Fit and transform
    X, y = preprocessor.fit_and_transform(df)
    
    # Save processed data
    os.makedirs(output_dir, exist_ok=True)
    X.to_csv(f"{output_dir}/X_processed.csv", index=False)
    y.to_csv(f"{output_dir}/y_processed.csv", index=False)
    
    # Save preprocessor
    preprocessor.save_preprocessor()
    
    logger.info(f"Processed data saved to {output_dir}")


if __name__ == "__main__":
    preprocess_pipeline("data/raw/telco_churn.csv")
