# Customer Churn MLOps Project

A complete production-grade Machine Learning project for predicting customer churn using MLOps best practices.

## 📋 Project Overview

This project implements an end-to-end customer churn prediction system with:

- **Git Version Control**: Full version control with `.gitignore` for sensitive files
- **DVC Data Versioning**: Track data and model versions with DVC
- **MLflow Experiment Tracking**: Log and compare ML experiments
- **Apache Airflow Orchestration**: Automate the ML pipeline
- **FastAPI REST API**: Serve predictions via HTTP endpoints
- **Docker Containerization**: Package the application for deployment
- **DAGsHub Integration**: Collaborate on ML projects

## 📁 Project Structure

```
customer-churn-mlops/
├── data/
│   ├── raw/                          # Raw dataset
│   └── processed/                    # Processed features and target
├── src/
│   ├── data_ingestion.py            # Data loading and validation
│   ├── preprocessing.py             # Data cleaning and feature engineering
│   ├── train.py                     # Model training
│   └── evaluate.py                  # Model evaluation
├── airflow_dags/
│   └── churn_pipeline_dag.py        # Airflow DAG definition
├── api/
│   └── main.py                      # FastAPI application
├── models/                           # Trained models and preprocessor
├── notebooks/                        # Jupyter notebooks for exploration
├── dvc.yaml                         # DVC pipeline configuration
├── Dockerfile                       # Docker configuration
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Git ignore rules
└── README.md                        # This file
```

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.9+
- pip or conda
- Docker (optional, for containerization)
- Git (for version control)

### 2. Installation

Clone the repository:
```bash
git clone https://github.com/yourusername/customer-churn-mlops.git
cd customer-churn-mlops
```

Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Running the DVC Pipeline

Initialize DVC:
```bash
dvc init
git add .dvc .dvcignore
git commit -m "Initialize DVC"
```

Run the complete pipeline:
```bash
dvc repro
```

Or run individual stages:
```bash
# Data ingestion
dvc repro dvc.yaml:data_ingestion

# Preprocessing
dvc repro dvc.yaml:preprocessing

# Training
dvc repro dvc.yaml:training

# Evaluation
dvc repro dvc.yaml:evaluation
```

View pipeline DAG:
```bash
dvc dag
```

### 4. Running Apache Airflow

Initialize Airflow:
```bash
export AIRFLOW_HOME=$(pwd)
airflow db init
```

Create an admin user:
```bash
airflow users create \
  --username admin \
  --password admin \
  --firstname Admin \
  --lastname User \
  --role Admin \
  --email admin@example.com
```

Start the Airflow webserver:
```bash
airflow webserver --port 8080
```

In another terminal, start the scheduler:
```bash
airflow scheduler
```

Access Airflow UI at `http://localhost:8080`

Trigger the DAG:
```bash
airflow dags trigger customer_churn_mlops_pipeline
```

### 5. Running the FastAPI Server

Start the API:
```bash
python api/main.py
```

Or with uvicorn directly:
```bash
uvicorn api.main:app --reload
```

The API will be available at `http://localhost:8000`

### 6. API Endpoints

#### Health Check
```bash
curl http://localhost:8000/health
```

#### Single Prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 24,
    "MonthlyCharges": 65.5,
    "TotalCharges": 1500.0
  }'
```

#### Batch Prediction
```bash
curl -X POST http://localhost:8000/batch_predict \
  -H "Content-Type: application/json" \
  -d '[
    {"tenure": 24, "MonthlyCharges": 65.5, "TotalCharges": 1500.0},
    {"tenure": 12, "MonthlyCharges": 85.0, "TotalCharges": 1020.0}
  ]'
```

#### Model Info
```bash
curl http://localhost:8000/model-info
```

View interactive API docs:
```
http://localhost:8000/docs
```

### 7. Docker Deployment

Build the Docker image:
```bash
docker build -t customer-churn-api:latest .
```

Run the container:
```bash
docker run -p 8000:8000 customer-churn-api:latest
```

With volume mount for models:
```bash
docker run -p 8000:8000 -v $(pwd)/models:/app/models customer-churn-api:latest
```

## 📊 Data Engineering

### Data Sources
- Telco Customer Churn dataset from IBM
- Automatically downloaded from online source or load from local file

### Data Processing
1. **Loading**: Load CSV with pandas
2. **Validation**: Check for required columns and data quality
3. **Missing Values**: Handle missing values in TotalCharges
4. **Encoding**: Label encode categorical variables
5. **Scaling**: Standardize numeric features using StandardScaler
6. **Feature Engineering**: Create relevant features for modeling

### Processed Data
- Features saved to `data/processed/X_processed.csv`
- Target saved to `data/processed/y_processed.csv`
- Preprocessor saved to `models/preprocessor.pkl`

## 🤖 Model Development

### Models Trained
1. **Logistic Regression**: Fast baseline model
2. **Random Forest**: Ensemble model with feature importance
3. **Gradient Boosting**: High-performance model

### Evaluation Metrics
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction accuracy
- **Recall**: True positive detection rate
- **F1 Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve

### Experiment Tracking
All experiments are logged with MLflow:
```bash
# View experiments
mlflow ui --backend-store-uri sqlite:///mlruns.db

# Access at http://localhost:5000
```

### Model Selection
The best model is selected based on F1 score and automatically registered.

## 🔄 Airflow Orchestration

### DAG Tasks
1. **Ingest Data**: Load data from source
2. **Validate Data**: Check data quality
3. **Feature Engineering**: Preprocess data
4. **Train Model**: Train all models
5. **Evaluate Model**: Evaluate performance
6. **Register Model**: Register best model

### Task Dependencies
```
ingest_data → validate_data → feature_engineering → train_model → evaluate_model → register_model
```

### Schedule
- Default: Monthly execution
- Configurable via Airflow UI

## 📡 FastAPI REST API

### Features
- **Async Endpoints**: Built with async/await for performance
- **Input Validation**: Pydantic models for request validation
- **Error Handling**: Comprehensive error messages
- **Health Checks**: Endpoint for service health
- **Interactive Docs**: Swagger UI and ReDoc

### Response Format
```json
{
  "churn_probability": 0.85,
  "prediction": "Yes",
  "confidence": 89.5
}
```

## 📦 Git Version Control

### Initialization
```bash
git init
git add .
git commit -m "Initial commit: MLOps project setup"
```

### Pushing to GitHub
```bash
git remote add origin https://github.com/yourusername/customer-churn-mlops.git
git branch -M main
git push -u origin main
```

### .gitignore
The project includes `.gitignore` to exclude:
- Virtual environment (`venv/`)
- Data files (`data/`)
- Model files (`models/`)
- MLflow logs (`mlruns/`)
- Python cache (`__pycache__/`, `.pyc`)
- IDE files (`.vscode/`, `.idea/`)
- Environment files (`.env`)

## 🚀 DAGsHub Integration

### Setup
```bash
dvc remote add -d myremote https://dagshub.com/yourusername/customer-churn-mlops.dvc
dvc push
```

### Pushing Code to DAGsHub
```bash
git remote add dagshub https://dagshub.com/yourusername/customer-churn-mlops.git
git push dagshub main
```

### Collaborate
- Use DAGsHub for experiment tracking
- Share results with team
- Version models and datasets
- Compare experiments

## 🔍 Monitoring and Logging

### Application Logging
All modules use Python's logging module configured to INFO level.

### MLflow Tracking
```bash
mlflow ui
```

### DVC Metrics
```bash
dvc metrics show
dvc metrics compare
```

## 🐛 Troubleshooting

### Data not loading
- Check internet connection for remote data source
- Ensure `data/raw/` directory exists
- Verify CSV file format

### Model prediction fails
- Ensure models are trained (run DVC pipeline first)
- Check input feature format matches training data
- Verify preprocessor is loaded correctly

### Airflow tasks fail
- Check logs in Airflow UI
- Verify Python dependencies are installed
- Ensure data files are in correct locations

### API connection errors
- Verify FastAPI server is running
- Check if port 8000 is available
- Look at server logs for detailed errors

## 📚 Documentation

### Source Code Documentation
All modules include docstrings explaining functions and classes.

### API Documentation
Access interactive API docs at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### DVC Documentation
```bash
dvc help
dvc dag
dvc status
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 📞 Contact

For questions or issues, please open a GitHub issue or contact the project maintainer.

## 🎓 Learning Resources

- [MLOps Best Practices](https://ml-ops.systems/)
- [DVC Documentation](https://dvc.org/doc)
- [MLflow Tutorial](https://mlflow.org/docs/latest/index.html)
- [Apache Airflow](https://airflow.apache.org/docs/)
- [FastAPI Guide](https://fastapi.tiangolo.com/)
- [Docker Documentation](https://docs.docker.com/)

## 📈 Project Roadmap

- [ ] Add model explainability (SHAP, LIME)
- [ ] Implement data drift detection
- [ ] Add model monitoring dashboard
- [ ] Implement blue-green deployment strategy
- [ ] Add A/B testing framework
- [ ] Integrate with Kubernetes
- [ ] Add security and authentication
- [ ] Performance optimization

---

**Last Updated**: 2024
**Status**: Production Ready
