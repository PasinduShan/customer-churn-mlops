# Index of Files - Customer Churn MLOps Project

## 📖 Documentation Files

### Start Here
- **[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)** - High-level project overview and features
- **[README.md](README.md)** - Comprehensive documentation and setup guide
- **[QUICKSTART.md](QUICKSTART.md)** - Quick reference for common commands

### Reference Guides
- **[API_EXAMPLES.md](API_EXAMPLES.md)** - API usage examples and testing
- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Architectural decisions and design
- **[CONTRIBUTING.md](CONTRIBUTING.md)** - Guidelines for contributing
- **[LICENSE](LICENSE)** - MIT License

## 🔧 Configuration Files

### Environment & Dependencies
- **[requirements.txt](requirements.txt)** - Python package dependencies
- **[.env.example](.env.example)** - Environment variables template
- **[setup.py](setup.py)** - Package installation configuration
- **[pyproject.toml](pyproject.toml)** - Project metadata and tool configuration

### Version Control
- **[.gitignore](.gitignore)** - Git ignore patterns
- **[.dvcignore](.dvcignore)** - DVC ignore patterns

### Build & Container
- **[Dockerfile](Dockerfile)** - Docker image configuration
- **[docker-compose.yml](docker-compose.yml)** - Multi-container orchestration
- **[Makefile](Makefile)** - Common commands and shortcuts

### ML Pipeline & Testing
- **[dvc.yaml](dvc.yaml)** - DVC pipeline stages
- **[pytest.ini](pytest.ini)** - Pytest configuration

## 📁 Source Code

### Core ML Pipeline

#### Data Engineering
- **[src/data_ingestion.py](src/data_ingestion.py)** 
  - Load dataset from online source
  - Validate data quality
  - Save raw data
  - Get data statistics

#### Data Preprocessing
- **[src/preprocessing.py](src/preprocessing.py)**
  - Handle missing values (TotalCharges)
  - Encode categorical variables
  - Scale numeric features
  - Serialize preprocessor

#### Model Training
- **[src/train.py](src/train.py)**
  - Train Logistic Regression
  - Train Random Forest
  - Train Gradient Boosting
  - Log metrics with MLflow
  - Save trained models

#### Model Evaluation
- **[src/evaluate.py](src/evaluate.py)**
  - Load trained models
  - Compute metrics
  - Generate confusion matrices
  - Create comparison reports
  - Generate JSON evaluation report

### Utilities
- **[src/__init__.py](src/__init__.py)** - Package initialization
- **[src/config.py](src/config.py)** - Configuration management
- **[src/utils.py](src/utils.py)** - Utility functions

### API & Serving
- **[api/main.py](api/main.py)**
  - FastAPI application
  - REST endpoints for prediction
  - Health checks
  - Model information
  - Batch prediction support
  - Swagger UI and ReDoc documentation

### Workflow Orchestration
- **[airflow_dags/churn_pipeline_dag.py](airflow_dags/churn_pipeline_dag.py)**
  - Data ingestion task
  - Data validation task
  - Feature engineering task
  - Model training task
  - Model evaluation task
  - Model registration task
  - Task dependencies and scheduling

## 🧪 Testing

- **[tests/test_pipeline.py](tests/test_pipeline.py)** - Unit tests for pipeline modules
- **[tests/test_integration.py](tests/test_integration.py)** - Integration tests
- **[tests/__init__.py](tests/__init__.py)** - Tests package initialization

## 📊 Data Directories

- **[data/raw/](data/raw/)** - Raw input data (will be populated after running pipeline)
- **[data/processed/](data/processed/)** - Processed features and targets

## 🤖 Model Storage

- **[models/](models/)** - Trained model files
  - `logistic_regression.pkl` - Logistic Regression model
  - `random_forest.pkl` - Random Forest model
  - `gradient_boosting.pkl` - Gradient Boosting model
  - `preprocessor.pkl` - Data preprocessor

## 📓 Notebooks

- **[notebooks/](notebooks/)** - Jupyter notebooks for exploration
- **[notebooks/README.md](notebooks/README.md)** - Notebook guidelines

## 🚀 Execution Scripts

- **[run_pipeline.py](run_pipeline.py)** - Quick start script to run entire pipeline

---

## 🗺️ File Organization by Purpose

### For Setup & Installation
1. `README.md` - Comprehensive guide
2. `QUICKSTART.md` - Fast reference
3. `requirements.txt` - Dependencies
4. `.env.example` - Environment template

### For Running ML Pipeline
1. `run_pipeline.py` - Quick start
2. `src/data_ingestion.py` - Load data
3. `src/preprocessing.py` - Prepare data
4. `src/train.py` - Train models
5. `src/evaluate.py` - Evaluate models

### For Orchestration
1. `dvc.yaml` - DVC pipeline
2. `airflow_dags/churn_pipeline_dag.py` - Airflow workflow

### For API & Serving
1. `api/main.py` - FastAPI application
2. `Dockerfile` - Container image
3. `docker-compose.yml` - Multi-service setup

### For Development
1. `Makefile` - Common commands
2. `setup.py` - Package setup
3. `pyproject.toml` - Tool configuration
4. `tests/` - Test files
5. `notebooks/` - Exploration notebooks

### For Production
1. `ARCHITECTURE.md` - Design decisions
2. `CONTRIBUTING.md` - Collaboration guidelines
3. `LICENSE` - Legal information

---

## 📋 File Statistics

```
Documentation Files:     8
Configuration Files:    10
Source Code Files:      10
Test Files:             3
Data Directories:       2
Total Files:           ~33
Total Lines of Code:   ~3000+
```

---

## 🔍 Quick File Lookup

### "I want to..."

| Goal | File |
|------|------|
| **Understand the project** | PROJECT_OVERVIEW.md |
| **Set up the project** | README.md |
| **Find a command** | QUICKSTART.md or Makefile |
| **See API examples** | API_EXAMPLES.md |
| **Understand architecture** | ARCHITECTURE.md |
| **Load data** | src/data_ingestion.py |
| **Preprocess data** | src/preprocessing.py |
| **Train models** | src/train.py |
| **Evaluate models** | src/evaluate.py |
| **Use the API** | api/main.py |
| **Schedule tasks** | airflow_dags/churn_pipeline_dag.py |
| **Run DVC pipeline** | dvc.yaml |
| **Deploy with Docker** | Dockerfile, docker-compose.yml |
| **Run tests** | tests/test_pipeline.py, tests/test_integration.py |
| **Configure tools** | pyproject.toml, pytest.ini |
| **Install packages** | requirements.txt |
| **Contribute code** | CONTRIBUTING.md |

---

## 📞 Support & Resources

### Documentation
- README.md - Complete guide with instructions
- PROJECT_OVERVIEW.md - High-level overview
- QUICKSTART.md - Command reference
- API_EXAMPLES.md - Usage examples

### Code Quality
- tests/ - Unit and integration tests
- Makefile - Quality commands (lint, format, test)
- pyproject.toml - Tool configurations

### Learning
- ARCHITECTURE.md - Design patterns
- Code comments - Inline documentation
- Docstrings - Function documentation
- CONTRIBUTING.md - Contribution guidelines

---

## 🎯 Project Workflow

```
1. Setup
   └─→ requirements.txt
       .env.example
       setup.py

2. Development
   └─→ src/ (data, preprocessing, train, evaluate)
       tests/
       api/main.py
       Makefile

3. Orchestration
   └─→ dvc.yaml
       airflow_dags/churn_pipeline_dag.py
       run_pipeline.py

4. Deployment
   └─→ Dockerfile
       docker-compose.yml
       ARCHITECTURE.md

5. Documentation
   └─→ README.md
       PROJECT_OVERVIEW.md
       QUICKSTART.md
       CONTRIBUTING.md
```

---

**Last Updated**: 2024
**Project Status**: Production Ready
**Total Size**: Comprehensive MLOps Project with 30+ files
