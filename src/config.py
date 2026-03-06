"""
Configuration module for the project
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW_PATH = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"
MODELS_PATH = PROJECT_ROOT / "models"
NOTEBOOKS_PATH = PROJECT_ROOT / "notebooks"

# Create directories if they don't exist
for path in [DATA_RAW_PATH, DATA_PROCESSED_PATH, MODELS_PATH, NOTEBOOKS_PATH]:
    path.mkdir(parents=True, exist_ok=True)

# Configuration parameters
CONFIG = {
    # Data configuration
    "data_raw_path": str(DATA_RAW_PATH),
    "data_processed_path": str(DATA_PROCESSED_PATH),
    "models_path": str(MODELS_PATH),
    
    # Model configuration
    "random_state": int(os.getenv("RANDOM_STATE", 42)),
    "test_size": 0.2,
    "val_size": 0.1,
    
    # Training configuration
    "n_estimators": 100,
    "max_depth": 15,
    "learning_rate": 0.1,
    
    # API configuration
    "api_host": os.getenv("API_HOST", "0.0.0.0"),
    "api_port": int(os.getenv("API_PORT", 8000)),
    "api_workers": int(os.getenv("API_WORKERS", 4)),
    
    # MLflow configuration
    "mlflow_tracking_uri": os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"),
    
    # Logging configuration
    "log_level": os.getenv("LOG_LEVEL", "INFO"),
}

if __name__ == "__main__":
    import json
    print(json.dumps(CONFIG, indent=2))
