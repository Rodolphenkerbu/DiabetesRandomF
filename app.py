#============================================
# Imports
#============================================

from fastapi import FastAPI
from pathlib import Path
import json

app = FastAPI()

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"

#============================================
# Home Endpoint
#============================================

@app.get("/")
def home():
    return {
        "message": "Diabetes Readmission API is running"
    }

#============================================
# Health Endpoint
#============================================

@app.get("/health")
def health():
    return {
        "status": "healthy"
    }

#============================================
# Model Metrics Endpoint
#============================================

@app.get("/metrics")
def metrics():
    with open(ARTIFACTS / "metrics.json") as f:
        return json.load(f)

#============================================
# VIF Endpoint
#============================================

@app.get("/vif")
def vif():
    with open(ARTIFACTS / "vif.json") as f:
        return json.load(f)