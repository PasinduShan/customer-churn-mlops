.PHONY: help install install-dev test lint format clean data train evaluate api serve all

help:
	@echo "Customer Churn MLOps - Available Commands"
	@echo "=========================================="
	@echo "  make install       - Install dependencies"
	@echo "  make install-dev   - Install development dependencies"
	@echo "  make data          - Run data ingestion and preprocessing"
	@echo "  make train         - Train all models"
	@echo "  make evaluate      - Evaluate trained models"
	@echo "  make api           - Start FastAPI server"
	@echo "  make mlflow        - Start MLflow tracking server"
	@echo "  make airflow-init  - Initialize Airflow"
	@echo "  make airflow-web   - Start Airflow webserver"
	@echo "  make airflow-sched - Start Airflow scheduler"
	@echo "  make docker-build  - Build Docker image"
	@echo "  make docker-run    - Run Docker container"
	@echo "  make docker-compose-up   - Start all services with docker-compose"
	@echo "  make docker-compose-down - Stop all services"
	@echo "  make pipeline      - Run complete pipeline"
	@echo "  make clean         - Clean cache and artifacts"
	@echo "  make format        - Format code with black"
	@echo "  make lint          - Run linting checks"

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install black pylint pytest pytest-cov jupyter

data:
	python src/data_ingestion.py
	python src/preprocessing.py

train:
	python src/train.py

evaluate:
	python src/evaluate.py

pipeline:
	python run_pipeline.py

dvc-repro:
	dvc repro

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlruns.db

api:
	python api/main.py

airflow-init:
	airflow db init
	airflow users create --username admin --password admin --firstname Admin --lastname User --role Admin --email admin@example.com || true

airflow-web:
	airflow webserver --port 8080

airflow-sched:
	airflow scheduler

docker-build:
	docker build -t customer-churn-api:latest .

docker-run:
	docker run -p 8000:8000 -v $(PWD)/models:/app/models customer-churn-api:latest

docker-compose-up:
	docker-compose up -d

docker-compose-down:
	docker-compose down

docker-compose-logs:
	docker-compose logs -f

format:
	black src/ api/ --line-length=100

lint:
	pylint src/ api/ --exit-zero

test:
	pytest tests/ -v --cov=src --cov=api

clean:
	rm -rf __pycache__ .pytest_cache .coverage htmlcov
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf .dvc/cache mlruns/
	rm -f best_model_name.txt evaluation_report.json model_comparison.csv

.DEFAULT_GOAL := help
