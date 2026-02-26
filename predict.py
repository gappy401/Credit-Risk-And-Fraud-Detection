"""
predict.py
Score a single transaction from the command line.
Usage: python predict.py
"""

import joblib
import numpy as np
import os

MODELS_DIR = "models"


def load_models():
    lr = joblib.load(f"{MODELS_DIR}/logistic_regression.pkl")
    rf = joblib.load(f"{MODELS_DIR}/random_forest.pkl")
    iso = joblib.load(f"{MODELS_DIR}/isolation_forest.pkl")
    scaler = joblib.load(f"{MODELS_DIR}/scaler.pkl")
    return lr, rf, iso, scaler


def score_transaction(features: np.ndarray, lr, rf, iso, scaler, threshold=0.4):
    """Score a single transaction and return detailed result."""
    # Scale Time and Amount
    features_scaled = features.copy()
    features_scaled[:, [0, 29]] = scaler.transform(features[:, [0, 29]])

    lr_prob = lr.predict_proba(features_scaled)[0][1]
    rf_prob = rf.predict_proba(features_scaled)[0][1]
    iso_raw = iso.predict(features_scaled)[0]
    iso_flag = 1 if iso_raw == -1 else 0

    lr_flag = int(lr_prob >= threshold)
    rf_flag = int(rf_prob >= threshold)
    votes = lr_flag + rf_flag + iso_flag
    ensemble_flag = int(votes >= 2)
    ensemble_prob = (lr_prob + rf_prob) / 2

    return {
        "fraud_flag": ensemble_flag,
        "fraud_probability": round(ensemble_prob * 100, 2),
        "model_votes": {
            "logistic_regression": lr_flag,
            "random_forest": rf_flag,
            "isolation_forest": iso_flag,
        },
        "risk_tier": (
            "HIGH" if ensemble_prob >= 0.75
            else "MEDIUM" if ensemble_prob >= 0.40
            else "LOW" if ensemble_prob >= 0.15
            else "MINIMAL"
        ),
    }


def main():
    print("=" * 50)
    print("FRAUD DETECTION — SINGLE TRANSACTION SCORER")
    print("=" * 50)

    if not os.path.exists(f"{MODELS_DIR}/random_forest.pkl"):
        print("ERROR: Models not found. Run `python train.py` first.")
        return

    lr, rf, iso, scaler = load_models()

    # Demo: use a sample transaction (replace with real values)
    # Format: [Time, V1..V28, Amount]
    sample_transaction = np.array([[
        0.0,          # Time
        -1.36, -0.07, 2.54, 1.38, -0.34,  # V1-V5
        0.46, 0.24, 0.10, 0.36, 0.09,      # V6-V10
        -0.55, -0.62, -0.99, -0.31, 1.47,  # V11-V15
        -0.47, 0.21, 0.03, 0.40, 0.25,     # V16-V20
        -0.02, 0.28, -0.11, 0.07, 0.13,    # V21-V25
        -0.19, 0.13, -0.02,                 # V26-V28
        149.62                              # Amount
    ]])

    result = score_transaction(sample_transaction, lr, rf, iso, scaler)

    print(f"\nTransaction Amount: $149.62")
    print(f"Fraud Flag:         {'🚨 FRAUD' if result['fraud_flag'] else '✅ LEGITIMATE'}")
    print(f"Fraud Probability:  {result['fraud_probability']}%")
    print(f"Risk Tier:          {result['risk_tier']}")
    print(f"\nModel Votes:")
    for model, vote in result["model_votes"].items():
        print(f"  {model:<25}: {'FRAUD' if vote else 'legit'}")


if __name__ == "__main__":
    main()
