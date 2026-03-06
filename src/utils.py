"""
Utility functions for the project
"""

import os
import pickle
import logging
import json
from typing import Dict, Any
from pathlib import Path

logger = logging.getLogger(__name__)


def save_json(data: Dict[str, Any], filepath: str) -> None:
    """Save data as JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    logger.info(f"Saved JSON to {filepath}")


def load_json(filepath: str) -> Dict[str, Any]:
    """Load data from JSON file."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    logger.info(f"Loaded JSON from {filepath}")
    return data


def save_pickle(obj: Any, filepath: str) -> None:
    """Save object as pickle file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)
    logger.info(f"Saved pickle to {filepath}")


def load_pickle(filepath: str) -> Any:
    """Load object from pickle file."""
    with open(filepath, 'rb') as f:
        obj = pickle.load(f)
    logger.info(f"Loaded pickle from {filepath}")
    return obj


def create_directories(paths: list) -> None:
    """Create multiple directories."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {path}")


def get_file_size(filepath: str) -> str:
    """Get human-readable file size."""
    size = os.path.getsize(filepath)
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def check_file_exists(filepath: str) -> bool:
    """Check if file exists."""
    exists = os.path.exists(filepath)
    status = "exists" if exists else "does not exist"
    logger.info(f"File {filepath} {status}")
    return exists
