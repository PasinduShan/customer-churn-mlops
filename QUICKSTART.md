"""
Quick Reference Guide for Common Commands
"""

# =======================
# ENVIRONMENT SETUP
# =======================

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# =======================
# DATA PIPELINE (DVC)
# =======================

# Initialize DVC
dvc init

# Run entire pipeline
dvc repro

# Run specific stage
dvc repro dvc.yaml:preprocessing

# View pipeline DAG
dvc dag

# Check pipeline status
dvc status

# =======================
# MACHINE LEARNING
# =======================

# Run complete pipeline (all steps)
python run_pipeline.py

# Data ingestion only
python src/data_ingestion.py

# Data preprocessing only
python src/preprocessing.py

# Model training only
python src/train.py

# Model evaluation only
python src/evaluate.py

# =======================
# EXPERIMENT TRACKING (MLflow)
# =======================

# Start MLflow UI
mlflow ui

# View runs
mlflow experiments list

# Compare models
mlflow runs compare

# =======================
# AIRFLOW ORCHESTRATION
# =======================

# Initialize Airflow
export AIRFLOW_HOME=$(pwd)
airflow db init

# Create admin user
airflow users create --username admin --password admin \
  --firstname Admin --lastname User --role Admin --email admin@example.com

# Start webserver (port 8080)
airflow webserver --port 8080

# Start scheduler (new terminal)
airflow scheduler

# Trigger DAG
airflow dags trigger customer_churn_mlops_pipeline

# View DAG
airflow dags list
airflow tasks list customer_churn_mlops_pipeline

# =======================
# API SERVER
# =======================

# Start FastAPI server
python api/main.py

# Or with uvicorn
uvicorn api.main:app --reload

# Access API
# - Swagger UI: http://localhost:8000/docs
# - ReDoc: http://localhost:8000/redoc
# - Health check: http://localhost:8000/health

# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure": 24, "MonthlyCharges": 65.5, "TotalCharges": 1500.0}'

# =======================
# DOCKER
# =======================

# Build image
docker build -t customer-churn-api:latest .

# Run container
docker run -p 8000:8000 customer-churn-api:latest

# Run with docker-compose (all services)
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down

# =======================
# TESTING
# =======================

# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=src --cov=api

# Run specific test file
pytest tests/test_pipeline.py -v

# =======================
# CODE QUALITY
# =======================

# Format code with black
make format
# or
black src/ api/

# Lint code
make lint
# or
pylint src/ api/

# =======================
# GIT VERSION CONTROL
# =======================

# Initialize Git
git init

# Add all files
git add .

# Commit
git commit -m "Initial commit: MLOps project setup"

# Add remote
git remote add origin https://github.com/yourusername/repo

# Push to GitHub
git push -u origin main

# =======================
# MAKEFILE SHORTCUTS
# =======================

# View available commands
make help

# Install dependencies
make install

# Run complete pipeline
make pipeline

# Start API
make api

# Start MLflow
make mlflow

# Start Airflow webserver
make airflow-web

# Build Docker image
make docker-build

# Run Docker container
make docker-run

# =======================
# USEFUL GIT COMMANDS
# =======================

# Check status
git status

# View log
git log --oneline

# Create new branch
git checkout -b feature/name

# Switch branch
git checkout main

# Commit changes
git commit -am "message"

# Push changes
git push origin feature/name

# Create pull request on GitHub

# =======================
# DEBUGGING
# =======================

# Check Python version
python --version

# List installed packages
pip list

# Check virtual environment
which python

# Clear cache
find . -type d -name __pycache__ -exec rm -r {} +

# =======================
# PROJECT STRUCTURE
# =======================

customer-churn-mlops/
├── data/                       # Data files
│   ├── raw/                   # Raw dataset
│   └── processed/             # Processed features
├── src/                        # Source code
│   ├── data_ingestion.py      # Load and validate data
│   ├── preprocessing.py       # Clean and transform data
│   ├── train.py               # Train models
│   ├── evaluate.py            # Evaluate models
│   ├── config.py              # Configuration
│   └── utils.py               # Utility functions
├── models/                     # Trained models
├── airflow_dags/              # Airflow DAGs
│   └── churn_pipeline_dag.py  # Main DAG
├── api/                        # FastAPI application
│   └── main.py                # API endpoints
├── tests/                      # Test files
├── notebooks/                 # Jupyter notebooks
├── dvc.yaml                   # DVC pipeline
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Container config
├── docker-compose.yml         # Compose config
├── Makefile                   # Make commands
└── README.md                  # Documentation

# =======================
# TIPS & TRICKS
# =======================

# Run pipeline in background
nohup dvc repro &

# Monitor background process
tail -f nohup.out

# Kill background process
pkill -f "dvc repro"

# Cache Python packages
pip cache purge

# Update all packages
pip install --upgrade -r requirements.txt

# Generate requirements from current env
pip freeze > requirements.txt

# =======================
# COMMON ISSUES & SOLUTIONS
# =======================

# Module not found error
# Solution: Ensure virtual environment is activated

# Permission denied
# Solution: Use 'chmod +x script.sh' for shell scripts

# Port already in use
# Solution: Use different port or kill process using port
# netstat -tulpn | grep :8000

# Out of memory
# Solution: Reduce batch size or use smaller dataset for testing

# Slow training
# Solution: Use GPU (if available) or reduce model complexity

# =======================
# RESOURCES
# =======================

# Official Documentation
# - DVC: https://dvc.org/doc
# - MLflow: https://mlflow.org/docs
# - Airflow: https://airflow.apache.org/docs
# - FastAPI: https://fastapi.tiangolo.com
# - Docker: https://docs.docker.com

# Learning Resources
# - MLOps Wikipedia: https://en.wikipedia.org/wiki/MLOps
# - ML Engineering: https://mlbook.explained.ai/
# - AWS MLOps: https://aws.amazon.com/sagemaker/mlops/
