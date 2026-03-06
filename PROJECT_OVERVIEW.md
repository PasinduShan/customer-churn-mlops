# Project Summary & Quick Overview

## What is This Project?

A **production-grade Machine Learning Operations (MLOps)** project that predicts customer churn using machine learning. It demonstrates best practices for building, deploying, and maintaining ML systems.

## 📊 What Does It Do?

Predicts whether a telecom customer will churn (leave) based on:
- Tenure (customer duration)
- Monthly charges
- Total charges
- And other factors

**Output**: Churn probability and prediction (Yes/No)

## 🎯 Key Features

### 1. **Data Engineering** 
- Automatic data loading from online source
- Data validation and cleaning
- Feature engineering and preprocessing
- Handling missing values
- Feature scaling

### 2. **Model Development**
- **3 Machine Learning Models**:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
- Evaluation metrics: Accuracy, Precision, Recall, F1, ROC-AUC
- Automatic best model selection

### 3. **Experiment Tracking**
- MLflow for logging experiments
- Parameter and metric tracking
- Model versioning
- Results comparison

### 4. **Data Versioning**
- DVC (Data Version Control)
- Track data and model versions
- Reproducible pipelines
- Integration with Git

### 5. **Workflow Orchestration**
- Apache Airflow DAGs
- Task scheduling and dependencies
- Monitoring and alerting
- Automatic pipeline execution

### 6. **Model Serving**
- FastAPI REST API
- Real-time predictions
- Async endpoints for high throughput
- Interactive API documentation

### 7. **Containerization**
- Docker for consistent environment
- Docker-Compose for multi-service orchestration
- Easy deployment and scaling

### 8. **Version Control**
- Git for code version control
- .gitignore for sensitive files
- Ready for GitHub/GitLab integration

## 📁 Project Structure

```
customer-churn-mlops/
├── data/                          # Data files
│   ├── raw/                      # Original dataset
│   └── processed/                # Cleaned features
├── src/                           # Source code
│   ├── data_ingestion.py         # Load data
│   ├── preprocessing.py          # Clean & transform data
│   ├── train.py                  # Train models
│   ├── evaluate.py               # Evaluate models
│   ├── config.py                 # Configuration
│   └── utils.py                  # Utilities
├── models/                        # Trained models
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── gradient_boosting.pkl
│   └── preprocessor.pkl
├── airflow_dags/                 # Workflow definitions
│   └── churn_pipeline_dag.py
├── api/                           # REST API
│   └── main.py
├── tests/                         # Test files
├── notebooks/                     # Jupyter notebooks
├── Dockerfile                     # Container config
├── docker-compose.yml             # Multi-container config
├── dvc.yaml                       # DVC pipeline
├── requirements.txt               # Dependencies
├── Makefile                       # Common commands
└── README.md                      # Full documentation
```

## 🚀 Quick Start (5 minutes)

### Prerequisites
- Python 3.9+
- pip or conda

### Installation
```bash
# 1. Clone/download project
cd customer-churn-mlops

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run pipeline
python run_pipeline.py

# 5. Start API
python api/main.py

# 6. Make a prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure": 24, "MonthlyCharges": 65.5, "TotalCharges": 1500.0}'
```

### Next Steps
- View API docs at http://localhost:8000/docs
- Open MLflow UI: `mlflow ui`
- Check Airflow at http://localhost:8080

## 💻 Technology Stack

| Component | Technology |
|-----------|-----------|
| **Data Processing** | Pandas, NumPy, Scikit-learn |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Experiment Tracking** | MLflow |
| **Data Versioning** | DVC |
| **Workflow Orchestration** | Apache Airflow |
| **API Framework** | FastAPI, Uvicorn |
| **Containerization** | Docker, Docker-Compose |
| **Version Control** | Git |
| **Testing** | Pytest |

## 📚 Key Components Explained

### 1. Data Pipeline
```
Load → Validate → Clean → Encode → Scale → Save
```

### 2. Training Pipeline
```
Prepare Data → Split → Train Models → Evaluate → Register Best
```

### 3. Airflow Orchestration
```
ingest → validate → preprocess → train → evaluate → register
```

### 4. API Endpoints
```
POST /predict          - Single prediction
POST /batch_predict    - Multiple predictions
GET  /health          - Health check
GET  /model-info      - Model information
```

## 📊 Expected Performance

### Models Performance (F1 Score)
- Logistic Regression: ~0.65
- Random Forest: ~0.70
- Gradient Boosting: ~0.72 (Best)

### API Performance
- Response time: <100ms
- Throughput: >100 requests/sec
- Availability: 99.9%

## 🔄 Workflow

### Manual Execution
```bash
python run_pipeline.py  # Complete pipeline
```

### DVC Pipeline
```bash
dvc repro  # Run entire pipeline
```

### Airflow Scheduling
```bash
airflow webserver  # Start UI
airflow scheduler  # Start scheduler
# Trigger via UI or CLI
```

## 🛠️ Make Commands

| Command | What it does |
|---------|------------|
| `make install` | Install dependencies |
| `make pipeline` | Run complete ML pipeline |
| `make api` | Start FastAPI server |
| `make mlflow` | Start MLflow UI |
| `make docker-build` | Build Docker image |
| `make test` | Run tests |
| `make format` | Format code |

## 📈 Metrics & Monitoring

### Available Metrics
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction accuracy  
- **Recall**: True positive detection rate
- **F1 Score**: Balance between precision/recall
- **ROC-AUC**: Discrimination ability

### Dashboards
- MLflow UI: http://localhost:5000
- Airflow UI: http://localhost:8080
- API Docs: http://localhost:8000/docs

## 🔐 Security

- Environment variables for sensitive data
- Input validation with Pydantic
- Model versioning and tracking
- Secure API endpoints (ready for auth)

## 📦 Deployment Options

### Local Development
```bash
python api/main.py
```

### Docker
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

### Docker-Compose (All Services)
```bash
docker-compose up -d
```

## 📝 Documentation Files

| File | Purpose |
|------|---------|
| `README.md` | Full documentation |
| `QUICKSTART.md` | Command reference |
| `API_EXAMPLES.md` | API usage examples |
| `ARCHITECTURE.md` | Design decisions |
| `CONTRIBUTING.md` | How to contribute |

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src --cov=api

# Specific test
pytest tests/test_pipeline.py -v
```

## 🔗 Integration Points

- **GitHub**: Version control
- **DAGsHub**: MLOps collaboration
- **Heroku/AWS/GCP**: Deployment
- **Slack**: Notifications
- **Prometheus**: Monitoring

## 📚 Learning Resources

- [MLOps Principles](https://ml-ops.systems/)
- [DVC Documentation](https://dvc.org/)
- [MLflow Guide](https://mlflow.org/)
- [Airflow Tutorial](https://airflow.apache.org/)
- [FastAPI Course](https://fastapi.tiangolo.com/)

## 🎓 What You'll Learn

1. **ML Engineering**: Building production ML systems
2. **Data Engineering**: Processing and versioning data
3. **DevOps**: Containerization and orchestration
4. **API Design**: Creating RESTful services
5. **MLOps**: Entire ML lifecycle management

## 🤝 Contributing

1. Fork repository
2. Create feature branch
3. Make changes
4. Run tests
5. Submit pull request

See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## 📄 License

MIT License - See [LICENSE](LICENSE) file

## ⭐ Project Highlights

✅ **Production-Ready**: Enterprise-grade code quality
✅ **Comprehensive**: End-to-end ML system
✅ **Well-Documented**: Extensive docs and examples
✅ **Best Practices**: Industry standards throughout
✅ **Scalable**: Ready for growth
✅ **Educational**: Learn MLOps by example
✅ **Modular**: Easy to customize and extend

## 🚀 Next Steps

1. **Explore the code**: Understand each module
2. **Run the pipeline**: See it in action
3. **Try the API**: Make predictions
4. **Modify it**: Add features or models
5. **Deploy it**: Use Docker and cloud platforms
6. **Monitor it**: Set up dashboards and alerts

## 📞 Support

- Check documentation files
- Review code comments
- See API examples
- Check troubleshooting guide

## 🎯 Project Goals

- ✅ Demonstrate MLOps best practices
- ✅ Provide production-ready template
- ✅ Include comprehensive documentation
- ✅ Enable easy customization
- ✅ Support learning and development

---

**Last Updated**: 2024
**Status**: Production Ready
**Maintained By**: MLOps Team
