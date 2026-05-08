import os, sys, mlflow, mlflow.sklearn, pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.dataprep import loadandprepare

def pltcm(model, X_test, y_test, title):
    cm = confusion_matrix(y_test, model.predict(X_test))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Churn", "Churn"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(f"Confusion Matrix - {title}")
    path = f"artifacts/cm-{title}.png"
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    return path

def experiment(model, modelname, params, X_train, y_train, X_test, y_test):
    with mlflow.start_run(run_name=modelname):
        # Training
        model.fit(X_train, y_train)
        ypred = model.predict(X_test)
        yprob = model.predict_proba(X_test)[:, 1]
        # Metrics
        metrics = {
            "accuracy": round(accuracy_score(y_test, ypred), 3),
            "auc": round(roc_auc_score(y_test, yprob), 3),
            "f1": round(f1_score(y_test, ypred), 3),
            "precision": round(precision_score(y_test, ypred), 3),
            "recall": round(recall_score(y_test, ypred), 3)
        }
        # MLflow Logging
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        # Confusion Matrix
        cmpath = pltcm(model, X_test, y_test, modelname)
        mlflow.log_artifact(cmpath)
        # Model Logging
        mlflow.sklearn.log_model(model, artifact_path="model")
        # Print Output
        print(f"Model: {modelname}")
        print(f"AUC: {metrics['auc']} | Accuracy: {metrics['accuracy']} | F1: {metrics['f1']}")
        
def main():
    # Loading & Preparng Data
    datapath = r"C:\Users\hamza\Downloads\TelcoChurnML\data\telcochurn.csv"
    X_train, X_test, y_train, y_test, scaler = loadandprepare(datapath)
    # Models & Hyperparameters
    mlflow.set_experiment("Telco Churn Prediction")
    os.makedirs("artifacts", exist_ok=True)
    experiments = [
        (LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42), "Logistic Regression", {"Model Type": "Logistic Regression", "Max Iterations": 1000, "Class Weight": "Balanced"}),
        (RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42), "Random Forest (100)", {"Model Type": "Random Forest", "N Estimators": 100, "Class Weight": "Balanced"}),
        (RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42), "Random Forest (200)", {"Model Type": "Random Forest", "N Estimators": 200, "Max Depth": 10, "Class Weight": "Balanced"}),
        (XGBClassifier(n_estimators=100, learning_rate=0.1, scale_pos_weight=3, random_state=42, eval_metric="logloss"), "XGBoost (100)", {"Model Type": "XGBoost", "N Estimators": 100, "Learning Rate": 0.1, "Scale Pos Weight": 3}),
        (XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6, scale_pos_weight=3, random_state=42, eval_metric="logloss"), "XGBoost (200)", {"Model Type": "XGBoost", "N Estimators": 200, "Learning Rate": 0.05, "Max Depth": 6, "Scale Pos Weight": 3})
    ]
    # Run Experiments
    for model, name, params in experiments:
        experiment(model, name, params, X_train, y_train, X_test, y_test)
    print("All experiments completed. Open MLflow UI to view results.")
    
if __name__ == "__main__":
    main()