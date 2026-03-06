"""
API Usage Examples and Testing Guide
"""

# =======================
# SINGLE PREDICTION
# =======================

# Using curl
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 24,
    "MonthlyCharges": 65.5,
    "TotalCharges": 1500.0
  }'

# Using Python requests
import requests

url = "http://localhost:8000/predict"
data = {
    "tenure": 24,
    "MonthlyCharges": 65.5,
    "TotalCharges": 1500.0
}
response = requests.post(url, json=data)
print(response.json())

# Using Python Pydantic
from pydantic import BaseModel

class CustomerFeatures(BaseModel):
    tenure: float
    MonthlyCharges: float
    TotalCharges: float

customer = CustomerFeatures(tenure=24, MonthlyCharges=65.5, TotalCharges=1500.0)
response = requests.post(url, json=customer.dict())
print(response.json())

# =======================
# BATCH PREDICTION
# =======================

# Using curl
curl -X POST http://localhost:8000/batch_predict \
  -H "Content-Type: application/json" \
  -d '[
    {"tenure": 24, "MonthlyCharges": 65.5, "TotalCharges": 1500.0},
    {"tenure": 12, "MonthlyCharges": 85.0, "TotalCharges": 1020.0},
    {"tenure": 48, "MonthlyCharges": 45.0, "TotalCharges": 2160.0}
  ]'

# Using Python
import requests

url = "http://localhost:8000/batch_predict"
customers = [
    {"tenure": 24, "MonthlyCharges": 65.5, "TotalCharges": 1500.0},
    {"tenure": 12, "MonthlyCharges": 85.0, "TotalCharges": 1020.0},
    {"tenure": 48, "MonthlyCharges": 45.0, "TotalCharges": 2160.0}
]
response = requests.post(url, json=customers)
print(response.json())

# =======================
# HEALTH CHECK
# =======================

# Using curl
curl http://localhost:8000/health

# Using Python
import requests
response = requests.get("http://localhost:8000/health")
print(response.json())

# =======================
# MODEL INFORMATION
# =======================

# Using curl
curl http://localhost:8000/model-info

# Using Python
import requests
response = requests.get("http://localhost:8000/model-info")
print(response.json())

# =======================
# API DOCUMENTATION
# =======================

# Interactive API documentation
# Swagger UI: http://localhost:8000/docs
# ReDoc: http://localhost:8000/redoc

# =======================
# RESPONSE FORMATS
# =======================

# Successful Prediction Response
{
  "churn_probability": 0.75,
  "prediction": "Yes",
  "confidence": 75.2
}

# Health Check Response
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "gradient_boosting"
}

# Model Info Response
{
  "model_name": "gradient_boosting",
  "model_type": "GradientBoostingClassifier",
  "feature_count": 50,
  "features": ["feature_1", "feature_2", ...],
  "status": "ready"
}

# Error Response
{
  "detail": "Model not loaded"
}

# =======================
# PERFORMANCE TESTING
# =======================

# Using Apache Bench
ab -n 100 -c 10 http://localhost:8000/health

# Using wrk (if installed)
wrk -t4 -c100 -d30s http://localhost:8000/health

# Using Python locust
pip install locust

# Create locustfile.py with:
from locust import HttpUser, task

class APIUser(HttpUser):
    @task
    def predict(self):
        self.client.post("/predict", json={
            "tenure": 24,
            "MonthlyCharges": 65.5,
            "TotalCharges": 1500.0
        })

# Run: locust -f locustfile.py -u 100 -r 10

# =======================
# INTEGRATION TESTING
# =======================

# Test with different customer profiles

# High-value customer (low churn risk)
{
  "tenure": 72,
  "MonthlyCharges": 50.0,
  "TotalCharges": 3600.0
}

# New customer (high churn risk)
{
  "tenure": 1,
  "MonthlyCharges": 95.0,
  "TotalCharges": 95.0
}

# Mid-tenure customer
{
  "tenure": 36,
  "MonthlyCharges": 70.0,
  "TotalCharges": 2520.0
}

# =======================
# MONITORING & LOGGING
# =======================

# Check API logs
tail -f api_logs.log

# Monitor API with Prometheus
# Install prometheus and configure scrape endpoint

# Docker logs
docker logs churn-api

# Kubernetes logs
kubectl logs deployment/churn-api -f

# =======================
# SECURITY CONSIDERATIONS
# =======================

# Add authentication (example with FastAPI security)
from fastapi.security import HTTPBearer

security = HTTPBearer()

@app.post("/predict")
async def predict(customer: CustomerFeatures, 
                 credentials: HTTPAuthCredentials = Depends(security)):
    # Validate token
    return prediction

# Rate limiting
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/predict")
@limiter.limit("100/minute")
async def predict(customer: CustomerFeatures):
    return prediction

# =======================
# DEPLOYMENT CONSIDERATIONS
# =======================

# Production checklist:
# □ Enable HTTPS
# □ Add authentication
# □ Set up rate limiting
# □ Configure CORS
# □ Add request validation
# □ Set up monitoring/alerting
# □ Configure auto-scaling
# □ Set up load balancer
# □ Add API versioning
# □ Document API changes

# =======================
# TROUBLESHOOTING
# =======================

# API not responding
# 1. Check if server is running
# 2. Verify port is not in use
# 3. Check firewall settings
# 4. Look at server logs

# Model not found
# 1. Ensure models are trained
# 2. Check models directory
# 3. Verify preprocessor is saved

# Prediction errors
# 1. Validate input features
# 2. Check feature format matches training data
# 3. Verify model file is not corrupted

# Slow predictions
# 1. Check server resources
# 2. Monitor model inference time
# 3. Consider model optimization
# 4. Use async endpoints

# =======================
# ADVANCED FEATURES
# =======================

# Model versioning endpoint
@app.get("/models")
async def list_models():
    """List available model versions"""
    return []

# Prediction explanation
@app.post("/predict-explain")
async def predict_explain(customer: CustomerFeatures):
    """Predict with SHAP explanations"""
    return {}

# Batch async processing
@app.post("/batch-predict-async")
async def batch_predict_async(job_id: str):
    """Submit batch job and get results later"""
    return {}

# Model retraining endpoint
@app.post("/retrain")
async def retrain_model():
    """Trigger model retraining"""
    return {}

# A/B testing endpoint
@app.post("/predict-ab")
async def predict_ab(customer: CustomerFeatures):
    """A/B test between models"""
    return {}
