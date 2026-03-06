# Architecture Decision Records

## Purpose

This document records important architectural decisions made during the development of the Customer Churn MLOps project.

## ADR-001: MLOps Pipeline Architecture

**Status**: Accepted

### Context
We need a modular, scalable architecture for the ML pipeline that can handle data engineering, model training, evaluation, and serving.

### Decision
Implemented a layered architecture with:
- **Data Layer**: Data ingestion and preprocessing
- **Modeling Layer**: Training and evaluation
- **Orchestration Layer**: Airflow for workflow management
- **Serving Layer**: FastAPI for model serving

### Rationale
- Clear separation of concerns
- Easy to test and maintain
- Scalable to production workloads
- Allows parallel development

---

## ADR-002: Experiment Tracking with MLflow

**Status**: Accepted

### Context
Need to track experiments, compare models, and manage model versions.

### Decision
Use MLflow for:
- Experiment tracking and logging
- Model versioning and registry
- Parameter and metric logging

### Rationale
- Industry standard tool
- Easy integration with scikit-learn models
- Built-in model serving capabilities
- Good UI for comparing experiments

---

## ADR-003: DVC for Data Versioning

**Status**: Accepted

### Context
Need to version control large data files and ensure reproducibility.

### Decision
Use DVC for:
- Data versioning
- Pipeline definition (dvc.yaml)
- Remote storage integration
- Experiment reproducibility

### Rationale
- Works well with Git
- Lightweight alternative to Git LFS
- Easy to set up and use
- Good integration with existing tools

---

## ADR-004: Airflow for Orchestration

**Status**: Accepted

### Context
Need to orchestrate complex ML workflows with dependencies and scheduling.

### Decision
Use Apache Airflow with:
- DAG-based task planning
- Dependency management
- Scheduling capabilities
- Monitoring and alerting

### Rationale
- Mature and widely used
- Good visualization of workflows
- Extensive documentation
- Can scale to production needs

---

## ADR-005: FastAPI for Model Serving

**Status**: Accepted

### Context
Need to serve predictions via REST API with good performance and async support.

### Decision
Use FastAPI with:
- Async endpoints for better throughput
- Automatic API documentation
- Built-in validation with Pydantic
- Health check endpoints

### Rationale
- Modern Python web framework
- Fast and efficient
- Easy to implement and test
- Great documentation

---

## ADR-006: Docker for Containerization

**Status**: Accepted

### Context
Need to package application for consistent deployment across environments.

### Decision
Create Dockerfile for API service and docker-compose for orchestrating all services.

### Rationale
- Industry standard containerization
- Easy deployment and scaling
- Reproducible environments
- Good integration with cloud platforms

---

## ADR-007: Multiple Model Comparison

**Status**: Accepted

### Context
Need to evaluate different models and select the best one.

### Decision
Train and evaluate:
- Logistic Regression (baseline)
- Random Forest (ensemble)
- Gradient Boosting (high performance)

Select best based on F1 score.

### Rationale
- Diverse modeling approaches
- F1 score balances precision and recall
- Automatic best model selection
- Easy to add more models

---

## ADR-008: Git Version Control with DVC Integration

**Status**: Accepted

### Context
Need both code and data versioning in a unified system.

### Decision
Use Git for code and DVC for data/models, with integration via:
- .gitignore for data/models
- dvc.lock for reproducibility
- dvc.yaml for pipeline definition

### Rationale
- Git is standard for code
- DVC doesn't conflict with Git
- Enables collaborative development
- Clear separation of concerns

---

## Future Considerations

1. **Model Explainability**: Add SHAP/LIME for model interpretation
2. **Data Drift**: Implement monitoring for data/concept drift
3. **Model Monitoring**: Add production monitoring dashboard
4. **A/B Testing**: Implement A/B testing framework
5. **Kubernetes**: Deploy to K8s for scalability
6. **Security**: Add authentication and authorization
7. **Feature Store**: Consider implementing feature store for large-scale use
