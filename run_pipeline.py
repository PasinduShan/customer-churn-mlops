"""
Quick start script for the MLOps project
Runs the complete pipeline from data ingestion to API serving
"""

import os
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_ingestion import load_dataset, validate_dataset, save_raw_data
from src.preprocessing import preprocess_pipeline
from src.train import training_pipeline
from src.evaluate import evaluation_pipeline

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Run complete pipeline."""
    logger.info("=" * 60)
    logger.info("Customer Churn MLOps - Quick Start Pipeline")
    logger.info("=" * 60)
    
    try:
        # Step 1: Data Ingestion
        logger.info("\n[STEP 1] Data Ingestion")
        df = load_dataset()
        if validate_dataset(df):
            save_raw_data(df)
            logger.info("✓ Data ingestion completed")
        else:
            logger.error("✗ Data validation failed")
            return
        
        # Step 2: Preprocessing
        logger.info("\n[STEP 2] Data Preprocessing")
        preprocess_pipeline("data/raw/telco_churn.csv")
        logger.info("✓ Preprocessing completed")
        
        # Step 3: Model Training
        logger.info("\n[STEP 3] Model Training")
        training_pipeline("data/processed/X_processed.csv", 
                         "data/processed/y_processed.csv")
        logger.info("✓ Training completed")
        
        # Step 4: Model Evaluation
        logger.info("\n[STEP 4] Model Evaluation")
        evaluation_pipeline("data/processed/X_processed.csv",
                           "data/processed/y_processed.csv")
        logger.info("✓ Evaluation completed")
        
        logger.info("\n" + "=" * 60)
        logger.info("Pipeline completed successfully!")
        logger.info("=" * 60)
        logger.info("\nNext steps:")
        logger.info("1. Start FastAPI server:")
        logger.info("   python api/main.py")
        logger.info("\n2. View MLflow experiments:")
        logger.info("   mlflow ui")
        logger.info("\n3. Access API docs:")
        logger.info("   http://localhost:8000/docs")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
