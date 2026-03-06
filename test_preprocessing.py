import pickle
import pandas as pd
import numpy as np

# Load preprocessor
with open('models/preprocessor.pkl', 'rb') as f:
    prep = pickle.load(f)

scaler = prep['scaler']
label_encoders = prep['label_encoders']
feature_names = prep['feature_names']

print("Feature names from preprocessor:", feature_names)
print("Number of features:", len(feature_names))

# Create a test sample
test_data = {
    'gender': 'Male',
    'tenure': 24,
    'MonthlyCharges': 65.5,
    'TotalCharges': 1560,
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': 'Fiber optic',
    'OnlineSecurity': 'Yes',
    'OnlineBackup': 'Yes',
    'DeviceProtection': 'Yes',
    'TechSupport': 'Yes',
    'StreamingTV': 'No',
    'StreamingMovies': 'Yes',
    'Contract': 'Two year',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Credit card (automatic)'
}

X = pd.DataFrame([test_data])
print("\nInput DataFrame columns:", X.columns.tolist())
print("Input DataFrame shape:", X.shape)

# Identify numeric and categorical columns
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

print("\nNumeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

# Apply label encoding
for col in categorical_cols:
    if col in label_encoders:
        print(f"Encoding {col} using label encoder")
        X[col] = label_encoders[col].transform(X[col].astype(str))
    else:
        print(f"WARNING: No label encoder for {col}")

print("\nAfter encoding:")
print(X.columns.tolist())

# Apply scaling
if scaler is not None and numeric_cols:
    X[numeric_cols] = scaler.transform(X[numeric_cols])
    print("Applied scaling to numeric columns")

print("\nAfter scaling:")
print(X.columns.tolist())
print("DataFrame shape:", X.shape)

# Select features in correct order
print("\nTrying to select features in order:", feature_names)
try:
    X_final = X[feature_names]
    print("Successfully selected features")
    print("Final shape:", X_final.shape)
    print("\nProcessed data:")
    print(X_final)
except KeyError as e:
    print(f"ERROR: {e}")
    print("Available columns:", X.columns.tolist())
