"""
Data Ingestion Module
Loads and validates the Telco Customer Churn dataset
"""

import os
import pandas as pd
import logging
from typing import Tuple

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_dataset(source: str = None) -> pd.DataFrame:
    """
    Load the Telco Customer Churn dataset.
    
    Args:
        source: Path to dataset or None to download from online source
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    logger.info("Loading customer churn dataset...")
    
    if source and os.path.exists(source):
        # Load from local source
        df = pd.read_csv(source)
        logger.info(f"Dataset loaded from {source}")
    else:
        # Load from online source
        url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
        df = pd.read_csv(url)
        logger.info("Dataset loaded from online source")
    
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Columns: {df.columns.tolist()}")
    
    return df


def validate_dataset(df: pd.DataFrame) -> bool:
    """
    Validate dataset integrity.
    
    Args:
        df: Input dataframe
        
    Returns:
        bool: True if valid, False otherwise
    """
    logger.info("Validating dataset...")
    
    # Check for empty dataset
    if df.empty:
        logger.error("Dataset is empty")
        return False
    
    # Check required columns
    required_columns = [
        'customerID', 'Churn', 'tenure', 'MonthlyCharges', 'TotalCharges'
    ]
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        return False
    
    logger.info("Dataset validation passed")
    return True


def save_raw_data(df: pd.DataFrame, output_path: str = "data/raw/telco_churn.csv") -> None:
    """
    Save raw dataset to file.
    
    Args:
        df: Input dataframe
        output_path: Output file path
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Raw dataset saved to {output_path}")


def get_data_info(df: pd.DataFrame) -> dict:
    """
    Get statistical information about the dataset.
    
    Args:
        df: Input dataframe
        
    Returns:
        dict: Dataset information
    """
    info = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "missing_values": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.to_dict(),
        "numeric_columns": df.select_dtypes(include=['number']).columns.tolist(),
        "categorical_columns": df.select_dtypes(include=['object']).columns.tolist(),
    }
    
    return info


if __name__ == "__main__":
    # Load and validate dataset
    df = load_dataset()
    
    if validate_dataset(df):
        save_raw_data(df)
        info = get_data_info(df)
        logger.info(f"Data Info: {info}")
