"""
Airflow DAG for Customer Churn Prediction Pipeline
Orchestrates the entire ML workflow
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_ingestion import load_dataset, validate_dataset, save_raw_data
from src.preprocessing import DataPreprocessor, preprocess_pipeline
from src.train import ModelTrainer, training_pipeline
from src.evaluate import ModelEvaluator, evaluation_pipeline

# Default DAG arguments
default_args = {
    'owner': 'mlops',
    'depends_on_past': False,
    'start_date': days_ago(1),
    'email': ['mlops@example.com'],
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# Define DAG
dag = DAG(
    'customer_churn_mlops_pipeline',
    default_args=default_args,
    description='MLOps pipeline for customer churn prediction',
    schedule_interval='@monthly',  # Run monthly
    tags=['mlops', 'churn-prediction'],
)


# Task 1: Ingest data
def ingest_data_task():
    """Task to ingest data from source."""
    print("Starting data ingestion task...")
    df = load_dataset()
    save_raw_data(df)
    print(f"Data ingestion completed. Shape: {df.shape}")


# Task 2: Validate data
def validate_data_task():
    """Task to validate ingested data."""
    print("Starting data validation task...")
    from src.data_ingestion import load_dataset
    df = load_dataset("data/raw/telco_churn.csv")
    is_valid = validate_dataset(df)
    if is_valid:
        print("Data validation passed")
    else:
        raise ValueError("Data validation failed")


# Task 3: Feature engineering / Preprocessing
def feature_engineering_task():
    """Task to perform feature engineering and preprocessing."""
    print("Starting feature engineering task...")
    preprocess_pipeline("data/raw/telco_churn.csv", "data/processed")
    print("Feature engineering completed")


# Task 4: Train model
def train_model_task():
    """Task to train ML models."""
    print("Starting model training task...")
    training_pipeline("data/processed/X_processed.csv", "data/processed/y_processed.csv")
    print("Model training completed")


# Task 5: Evaluate model
def evaluate_model_task():
    """Task to evaluate trained models."""
    print("Starting model evaluation task...")
    # For evaluation, we use the same data split during training
    evaluation_pipeline("data/processed/X_processed.csv", "data/processed/y_processed.csv")
    print("Model evaluation completed")


# Task 6: Register best model
def register_model_task():
    """Task to register the best model."""
    print("Starting model registration task...")
    import pickle
    import json
    
    # Load evaluation results
    with open('evaluation_report.json', 'r') as f:
        report = json.load(f)
    
    # Find best model based on F1 score
    best_model = max(report, key=lambda x: report[x]['metrics']['f1'])
    print(f"Best model registered: {best_model}")
    
    # In production, this would register to a model registry like MLflow
    with open('best_model_name.txt', 'w') as f:
        f.write(best_model)


# Define tasks
ingest_data = PythonOperator(
    task_id='ingest_data',
    python_callable=ingest_data_task,
    dag=dag,
)

validate_data = PythonOperator(
    task_id='validate_data',
    python_callable=validate_data_task,
    dag=dag,
)

feature_engineering = PythonOperator(
    task_id='feature_engineering',
    python_callable=feature_engineering_task,
    dag=dag,
)

train_model = PythonOperator(
    task_id='train_model',
    python_callable=train_model_task,
    dag=dag,
)

evaluate_model = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model_task,
    dag=dag,
)

register_model = PythonOperator(
    task_id='register_model',
    python_callable=register_model_task,
    dag=dag,
)

# Define task dependencies
ingest_data >> validate_data >> feature_engineering >> train_model >> evaluate_model >> register_model

if __name__ == "__main__":
    dag.cli()
