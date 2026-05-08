import os, sys, pickle, uvicorn, mlflow, mlflow.sklearn, numpy as np, pandas as pd
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Input Schema
class custfeatures(BaseModel):
    gender: int
    SeniorCitizen: int
    Partner: int
    Dependents: int
    tenure: float
    PhoneService: int
    MultipleLines: int
    OnlineSecurity: int
    OnlineBackup: int
    DeviceProtection: int
    TechSupport: int
    StreamingTV: int
    StreamingMovies: int
    PaperlessBilling: int
    MonthlyCharges: float
    TotalCharges: float
    InternetService_Fiber_optic: int
    InternetService_No: int
    Contract_One_year: int
    Contract_Two_year: int
    PaymentMethod_Credit_card_automatic: int
    PaymentMethod_Electronic_check: int
    PaymentMethod_Mailed_check: int
    
# App & Startup
app = FastAPI(title="Telco Churn ML", version="1.0")
model = None
scaler = None

@app.on_event("startup")
def loadart():
    global model, scaler
    # Loading Scaler
    scalerpt = os.path.join(os.path.dirname(__file__), "..", "artifacts", "scaler.pkl")
    with open(scalerpt, "rb") as f:
        scaler = pickle.load(f)
    # Loading Model
    mlflow.set_tracking_uri("http://localhost:5000")
    model = mlflow.sklearn.load_model("models:/TelcoChurnModel@production")
    print("Model and Scaler Loaded Successfully")
    
# Prediction Endpoint
@app.post("/predict")
def predictchurn(customer: custfeatures):
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model or Scaler not loaded")
    # Dataframe
    inpdict = {
        "gender": customer.gender,
        "SeniorCitizen": customer.SeniorCitizen,
        "Partner": customer.Partner,
        "Dependents": customer.Dependents,
        "tenure": customer.tenure,
        "PhoneService": customer.PhoneService,
        "MultipleLines": customer.MultipleLines,
        "OnlineSecurity": customer.OnlineSecurity,
        "OnlineBackup": customer.OnlineBackup,
        "DeviceProtection": customer.DeviceProtection,
        "TechSupport": customer.TechSupport,
        "StreamingTV": customer.StreamingTV,
        "StreamingMovies": customer.StreamingMovies,
        "PaperlessBilling": customer.PaperlessBilling,
        "MonthlyCharges": customer.MonthlyCharges,
        "TotalCharges": customer.TotalCharges,
        "InternetService_Fiber optic": customer.InternetService_Fiber_optic,
        "InternetService_No": customer.InternetService_No,
        "Contract_One year": customer.Contract_One_year,
        "Contract_Two year": customer.Contract_Two_year,
        "PaymentMethod_Credit card (automatic)": customer.PaymentMethod_Credit_card_automatic,
        "PaymentMethod_Electronic check": customer.PaymentMethod_Electronic_check,
        "PaymentMethod_Mailed check": customer.PaymentMethod_Mailed_check,
    }
    df = pd.DataFrame([inpdict])
    # Scaling Numerical Features
    numcols = ["tenure", "MonthlyCharges", "TotalCharges"]
    df[numcols] = scaler.transform(df[numcols])
    # Prediction
    prob = model.predict_proba(df)[0][1]
    pred = "Churn" if prob >= 0.5 else "Not Churn"
    return {"prediction": pred, "probability": round(float(prob), 3),"Confidence": f"{round(float(prob)*100, 1)}%"}

# Health Check
@app.get("/health")
def healthcheck():
    return {"status": "OK", "Model Loaded": model is not None, "Scaler Loaded": scaler is not None}

if __name__ == "__main__":
    uvicorn.run("src.serve:app", host="0.0.0.0", port=8000, reload=True)