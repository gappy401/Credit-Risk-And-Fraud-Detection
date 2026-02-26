"""
api/main.py
FastAPI deployment for real-time fraud scoring.
Accepts a transaction, runs through all three models,
returns ensemble prediction with risk score and explanation.

Run with: uvicorn api.main:app --reload
Docs at:  http://localhost:8000/docs
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
import time

# ── Load models ──────────────────────────────────────────────────────────────
def load_model(name):
    path = f"models/{name}.pkl"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}. Run train.py first.")
    return joblib.load(path)

try:
    lr_model = load_model("logistic_regression")
    rf_model = load_model("random_forest")
    iso_model = load_model("isolation_forest")
    scaler = load_model("scaler")
    models_loaded = True
except FileNotFoundError as e:
    print(f"WARNING: {e}")
    models_loaded = False


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description=(
        "Real-time fraud scoring using a three-model ensemble: "
        "Logistic Regression + Random Forest + Isolation Forest. "
        "Returns fraud probability, risk tier, and top risk indicators."
    ),
    version="1.0.0",
)


# ── Request/Response schemas ──────────────────────────────────────────────────
class Transaction(BaseModel):
    """
    Input: 30 features matching the Kaggle Credit Card Fraud dataset.
    V1-V28 are PCA-transformed features. Time and Amount are raw values.
    """
    Time: float = Field(..., description="Seconds elapsed since first transaction")
    V1: float; V2: float; V3: float; V4: float; V5: float
    V6: float; V7: float; V8: float; V9: float; V10: float
    V11: float; V12: float; V13: float; V14: float; V15: float
    V16: float; V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float; V25: float
    V26: float; V27: float; V28: float
    Amount: float = Field(..., description="Transaction amount in USD")

    class Config:
        json_schema_extra = {
            "example": {
                "Time": 100.0, "Amount": 149.62,
                "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
                "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
                "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
                "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
                "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
                "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
                "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
            }
        }


class FraudPrediction(BaseModel):
    transaction_id: Optional[str]
    fraud_flag: int
    fraud_probability: float
    risk_tier: str
    model_votes: dict
    top_risk_factors: List[str]
    response_time_ms: float
    recommendation: str


# ── Risk tier logic ───────────────────────────────────────────────────────────
def get_risk_tier(probability: float) -> tuple:
    if probability >= 0.75:
        return "HIGH", "Block transaction and alert customer immediately."
    elif probability >= 0.40:
        return "MEDIUM", "Flag for manual review before processing."
    elif probability >= 0.15:
        return "LOW", "Process with monitoring; log for pattern analysis."
    else:
        return "MINIMAL", "Process normally."


def get_top_risk_factors(features: np.ndarray, feature_names: list, n=5) -> List[str]:
    """Return top N features by absolute value (proxy for anomaly drivers)."""
    abs_vals = np.abs(features[0])
    top_idx = np.argsort(abs_vals)[::-1][:n]
    return [f"{feature_names[i]} (value: {features[0][i]:.3f})" for i in top_idx]


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "models_loaded": models_loaded,
        "version": "1.0.0",
    }


@app.post("/predict", response_model=FraudPrediction)
def predict_fraud(transaction: Transaction, transaction_id: Optional[str] = None):
    """
    Score a single transaction for fraud risk.
    Returns probability, risk tier, ensemble votes, and top risk factors.
    """
    start = time.time()

    if not models_loaded:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Run train.py first."
        )

    # Assemble feature array
    feature_names = (
        ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    )
    features = np.array([[getattr(transaction, f) for f in feature_names]])

    # Scale Time and Amount (columns 0 and 29)
    features_scaled = features.copy()
    features_scaled[:, [0, 29]] = scaler.transform(features[:, [0, 29]])

    # Model predictions
    lr_prob = lr_model.predict_proba(features_scaled)[0][1]
    rf_prob = rf_model.predict_proba(features_scaled)[0][1]
    iso_raw = iso_model.predict(features_scaled)[0]
    iso_flag = 1 if iso_raw == -1 else 0

    # Ensemble
    threshold = 0.4
    lr_flag = int(lr_prob >= threshold)
    rf_flag = int(rf_prob >= threshold)
    votes = lr_flag + rf_flag + iso_flag
    ensemble_flag = int(votes >= 2)
    ensemble_prob = round((lr_prob + rf_prob) / 2, 4)

    risk_tier, recommendation = get_risk_tier(ensemble_prob)
    top_factors = get_top_risk_factors(features_scaled, feature_names)

    elapsed = round((time.time() - start) * 1000, 2)

    return FraudPrediction(
        transaction_id=transaction_id or "N/A",
        fraud_flag=ensemble_flag,
        fraud_probability=ensemble_prob,
        risk_tier=risk_tier,
        model_votes={
            "logistic_regression": {"flag": lr_flag, "probability": round(lr_prob, 4)},
            "random_forest": {"flag": rf_flag, "probability": round(rf_prob, 4)},
            "isolation_forest": {"flag": iso_flag, "anomaly_score": "outlier" if iso_flag else "normal"},
        },
        top_risk_factors=top_factors,
        response_time_ms=elapsed,
        recommendation=recommendation,
    )


@app.post("/predict/batch")
def predict_batch(transactions: List[Transaction]):
    """Score multiple transactions at once."""
    results = []
    for i, t in enumerate(transactions):
        result = predict_fraud(t, transaction_id=f"batch_{i}")
        results.append(result)
    flagged = sum(r.fraud_flag for r in results)
    return {
        "total_transactions": len(results),
        "flagged_as_fraud": flagged,
        "fraud_rate": round(flagged / len(results) * 100, 2),
        "results": results,
    }
