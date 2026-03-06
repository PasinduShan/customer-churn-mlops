"""
FastAPI REST API for Customer Churn Prediction
Serves predictions using trained models
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pickle
import os
import logging
from typing import List, Optional
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Customer Churn Prediction API",
    description="MLOps API for predicting customer churn",
    version="1.0.0"
)

# Global variables for models and preprocessor
model = None
preprocessor = None
scaler = None
label_encoders = None
feature_names = None
best_model_name = None


class CustomerFeatures(BaseModel):
    """Input schema for customer features."""
    gender: str = Field(default="Male", description="Customer gender (Male/Female)")
    tenure: float = Field(..., description="Number of months customer has been with the company")
    MonthlyCharges: float = Field(..., description="Monthly charges for the customer")
    TotalCharges: float = Field(..., description="Total charges for the customer")
    SeniorCitizen: int = Field(default=0, description="Whether customer is a senior citizen (0 or 1)")
    Partner: str = Field(default="No", description="Whether customer has a partner (Yes/No)")
    Dependents: str = Field(default="No", description="Whether customer has dependents (Yes/No)")
    PhoneService: str = Field(default="Yes", description="Whether customer has phone service (Yes/No)")
    MultipleLines: str = Field(default="No", description="Whether customer has multiple lines (Yes/No)")
    InternetService: str = Field(default="Fiber optic", description="Type of internet service (DSL/Fiber optic/No)")
    OnlineSecurity: str = Field(default="No", description="Whether customer has online security (Yes/No)")
    OnlineBackup: str = Field(default="No", description="Whether customer has online backup (Yes/No)")
    DeviceProtection: str = Field(default="No", description="Whether customer has device protection (Yes/No)")
    TechSupport: str = Field(default="No", description="Whether customer has tech support (Yes/No)")
    StreamingTV: str = Field(default="No", description="Whether customer has streaming TV (Yes/No)")
    StreamingMovies: str = Field(default="No", description="Whether customer has streaming movies (Yes/No)")
    Contract: str = Field(default="Month-to-month", description="Type of contract (Month-to-month/One year/Two year)")
    PaperlessBilling: str = Field(default="Yes", description="Whether customer uses paperless billing (Yes/No)")
    PaymentMethod: str = Field(default="Electronic check", description="Payment method")
    
    class Config:
        example = {
            "gender": "Male",
            "tenure": 24,
            "MonthlyCharges": 65.5,
            "TotalCharges": 1560.0,
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "Yes",
            "Contract": "Two year",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Credit card (automatic)"
        }


class PredictionResponse(BaseModel):
    """Output schema for predictions."""
    churn_probability: float = Field(..., description="Probability of churn (0-1)")
    prediction: str = Field(..., description="Prediction: 'Yes' or 'No'")
    confidence: float = Field(..., description="Confidence of the prediction")


class HealthCheck(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_name: Optional[str] = None


def load_model_and_preprocessor(models_dir: str = "models"):
    """Load the best model and preprocessor."""
    global model, preprocessor, scaler, label_encoders, feature_names, best_model_name
    
    try:
        # Determine best model
        if os.path.exists("best_model_name.txt"):
            with open("best_model_name.txt", 'r') as f:
                best_model_name = f.read().strip()
        else:
            best_model_name = "gradient_boosting"  # Default
        
        # Load model
        model_path = os.path.join(models_dir, f"{best_model_name}.pkl")
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            logger.info(f"Loaded model: {best_model_name}")
        else:
            logger.warning(f"Model file not found at {model_path}")
        
        # Load preprocessor components
        preprocessor_path = os.path.join(models_dir, "preprocessor.pkl")
        if os.path.exists(preprocessor_path):
            with open(preprocessor_path, 'rb') as f:
                preprocessor = pickle.load(f)
            # Extract components from the saved dictionary
            scaler = preprocessor.get('scaler')
            label_encoders = preprocessor.get('label_encoders', {})
            feature_names = preprocessor.get('feature_names', [])
            logger.info("Loaded preprocessor components")
        else:
            logger.warning(f"Preprocessor file not found at {preprocessor_path}")
    
    except Exception as e:
        logger.error(f"Error loading model or preprocessor: {str(e)}")


@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    logger.info("Starting up API...")
    load_model_and_preprocessor()


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Customer Churn Prediction API",
        "docs": "/docs",
        "version": "1.0.0"
    }


@app.get("/health", response_model=HealthCheck, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthCheck(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        model_name=best_model_name
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(customer: CustomerFeatures):
    """
    Predict customer churn.
    
    Args:
        customer: Customer features
        
    Returns:
        PredictionResponse with churn probability and prediction
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if preprocessor is None or feature_names is None:
        raise HTTPException(status_code=503, detail="Preprocessor not loaded")
    
    try:
        # Create DataFrame from input
        features_dict = customer.dict()
        X = pd.DataFrame([features_dict])
        
        # Identify numeric and categorical columns
        numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        
        # Apply label encoding to categorical columns
        for col in categorical_cols:
            if col in label_encoders:
                X[col] = label_encoders[col].transform(X[col].astype(str))
        
        # Ensure columns are in the same order as the scaler expects
        # The scaler needs ALL columns in feature_names, not just numeric ones
        X_for_scaling = X[feature_names].copy()
        
        # Apply scaling using the scaler (it was fitted on all features)
        if scaler is not None:
            X_scaled = pd.DataFrame(
                scaler.transform(X_for_scaling),
                columns=feature_names
            )
        else:
            X_scaled = X_for_scaling
        
        # Make prediction
        prediction_proba = model.predict_proba(X_scaled)[0]
        prediction = model.predict(X_scaled)[0]
        
        # Format response
        churn_probability = float(prediction_proba[1])
        churn_prediction = "Yes" if prediction == 1 else "No"
        confidence = max(prediction_proba) * 100
        
        return PredictionResponse(
            churn_probability=churn_probability,
            prediction=churn_prediction,
            confidence=confidence
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")


@app.post("/batch_predict", tags=["Prediction"])
async def batch_predict(customers: List[CustomerFeatures]):
    """
    Predict churn for multiple customers.
    
    Args:
        customers: List of customer features
        
    Returns:
        List of predictions
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if preprocessor is None or feature_names is None:
        raise HTTPException(status_code=503, detail="Preprocessor not loaded")
    
    try:
        predictions = []
        
        for customer in customers:
            features_dict = customer.dict()
            X = pd.DataFrame([features_dict])
            
            # Identify numeric and categorical columns
            categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
            
            # Apply label encoding to categorical columns
            for col in categorical_cols:
                if col in label_encoders:
                    X[col] = label_encoders[col].transform(X[col].astype(str))
            
            # Ensure columns are in the same order as the scaler expects
            X_for_scaling = X[feature_names].copy()
            
            # Apply scaling using the scaler
            if scaler is not None:
                X_scaled = pd.DataFrame(
                    scaler.transform(X_for_scaling),
                    columns=feature_names
                )
            else:
                X_scaled = X_for_scaling
            
            prediction_proba = model.predict_proba(X_scaled)[0]
            prediction = model.predict(X_scaled)[0]
            
            predictions.append({
                "churn_probability": float(prediction_proba[1]),
                "prediction": "Yes" if prediction == 1 else "No",
                "confidence": float(max(prediction_proba) * 100)
            })
        
        return {"predictions": predictions}
    
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {str(e)}")


@app.get("/model-info", tags=["Info"])
async def model_info():
    """Get information about the loaded model."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_name": best_model_name,
        "model_type": str(type(model).__name__),
        "feature_count": len(feature_names) if feature_names else 0,
        "features": feature_names if feature_names else [],
        "status": "ready"
    }


if __name__ == "__main__":
    import uvicorn
    
    # Load models before running
    load_model_and_preprocessor()
    
    # Run the server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
