# Libraries
import os, pickle, pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def loadandprepare(datapath: str, testsize: float = 0.2, randomstate: int = 42):
    df = pd.read_csv(datapath)
    # Column Drop
    df.drop(columns=["customerID"], inplace=True)
    # Data Type Conversion
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    # Categorical Encoding
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    # One-Hot Encoding
    binarycols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    for col in binarycols:
        df[col] = df[col].map({"Yes": 1, "No": 0, "No phone service": 0, "No internet service": 0})
    # Gender Encoding
    df["gender"] = df["gender"].map({"Male": 1, "Female": 0})
    # One-Hot Encoding for Remaining Categorical Variables
    catcol = ["InternetService", "Contract", "PaymentMethod"]
    df = pd.get_dummies(df, columns=catcol, drop_first=True)
    # Feature-Target Split
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    # Scale Numerical Features
    numcols = ["tenure", "MonthlyCharges", "TotalCharges"]
    scaler = StandardScaler()
    X[numcols] = scaler.fit_transform(X[numcols]) 
    # Save Scaler
    os.makedirs("artifacts", exist_ok=True) if not os.path.exists("artifacts") else None
    with open("artifacts/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=testsize, random_state=randomstate)
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"Churn rate - Train: {y_train.mean():.3f} | Test: {y_test.mean():.3f}")
    print(f"Features: {list(X.columns)}")
    return X_train, X_test, y_train, y_test, scaler   
    