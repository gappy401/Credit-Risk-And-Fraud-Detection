"""
utils/preprocessing.py
Reusable data preprocessing pipeline for fraud detection.
Handles loading, cleaning, scaling, and class imbalance.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os


def load_data(filepath: str) -> pd.DataFrame:
    """Load and validate the credit card dataset."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}.\n"
            "Please download creditcard.csv from:\n"
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "and place it in the data/ folder."
        )
    df = pd.read_csv(filepath)
    print(f"Dataset loaded: {df.shape[0]:,} transactions, {df.shape[1]} features")
    print(f"Fraud rate: {df['Class'].mean()*100:.3f}%")
    print(f"Missing values: {df.isnull().sum().sum()}")
    return df


def explore_data(df: pd.DataFrame) -> dict:
    """Return key statistics for EDA reporting."""
    stats = {
        "total_transactions": len(df),
        "fraud_count": df["Class"].sum(),
        "legit_count": (df["Class"] == 0).sum(),
        "fraud_rate_pct": round(df["Class"].mean() * 100, 4),
        "avg_fraud_amount": round(df[df["Class"] == 1]["Amount"].mean(), 2),
        "avg_legit_amount": round(df[df["Class"] == 0]["Amount"].mean(), 2),
        "max_fraud_amount": round(df[df["Class"] == 1]["Amount"].max(), 2),
    }
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return stats


def preprocess(
    df: pd.DataFrame,
    test_size: float = 0.2,
    apply_smote: bool = True,
    random_state: int = 42,
    save_scaler: bool = True,
):
    """
    Full preprocessing pipeline:
    - Feature/target split
    - Train/test split (stratified)
    - Feature scaling (StandardScaler on Amount and Time)
    - SMOTE oversampling on training set only

    Returns: X_train, X_test, y_train, y_test, scaler
    """
    # Drop duplicates
    df = df.drop_duplicates()

    # Features and target
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Scale Amount and Time (PCA features V1-V28 are already scaled)
    scaler = StandardScaler()
    X = X.copy()
    X[["Amount", "Time"]] = scaler.fit_transform(X[["Amount", "Time"]])

    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"\nTrain size: {len(X_train):,} | Test size: {len(X_test):,}")
    print(f"Train fraud count before SMOTE: {y_train.sum():,}")

    # Apply SMOTE to training set only (never on test set — data leakage!)
    if apply_smote:
        sm = SMOTE(random_state=random_state)
        X_train, y_train = sm.fit_resample(X_train, y_train)
        print(f"Train size after SMOTE: {len(X_train):,} (balanced)")
        print(f"Train fraud count after SMOTE: {y_train.sum():,}")

    # Save scaler for API use
    if save_scaler:
        os.makedirs("models", exist_ok=True)
        joblib.dump(scaler, "models/scaler.pkl")
        print("Scaler saved to models/scaler.pkl")

    return X_train, X_test, y_train, y_test, scaler


def get_feature_names(df: pd.DataFrame) -> list:
    """Return feature column names."""
    return [col for col in df.columns if col != "Class"]
