from fastapi import FastAPI
from src import Diabetes

app = FastAPI()


@app.get("/")
def home():
    return {
        "message": "Diabetes Readmission API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.get("/metrics")
def metrics():
    return {
        "accuracy": Diabetes.accuracy,
        "precision": Diabetes.precision,
        "recall": Diabetes.recall,
        "f1_score": Diabetes.f1,
        "roc_auc": Diabetes.roc_auc
    }
@app.get("/vif")
def vif():
    return Diabetes.vif.to_dict(orient="records")