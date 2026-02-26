"""
train.py
Full training pipeline for the three-model fraud detection system.
Trains: Logistic Regression, Random Forest, Isolation Forest
Saves all models to models/ directory.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, roc_auc_score
from utils.preprocessing import load_data, explore_data, preprocess

DATA_PATH = "data/creditcard.csv"
MODELS_DIR = "models"


def train_logistic_regression(X_train, y_train):
    """
    Logistic Regression — fast, interpretable baseline.
    Good for understanding linear relationships between features and fraud.
    """
    print("\n--- Training Logistic Regression ---")
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",  # handles residual imbalance
        random_state=42,
        C=0.01,  # regularization to prevent overfitting
    )
    model.fit(X_train, y_train)
    print("Logistic Regression training complete.")
    return model


def train_random_forest(X_train, y_train):
    """
    Random Forest — high accuracy, feature importance for risk segmentation.
    This is the primary production model.
    """
    print("\n--- Training Random Forest ---")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,  # use all CPU cores
    )
    model.fit(X_train, y_train)
    print("Random Forest training complete.")
    return model


def train_isolation_forest(X_train):
    """
    Isolation Forest — unsupervised anomaly detection.
    Doesn't need fraud labels; learns what 'normal' looks like
    and flags outliers. Catches novel fraud patterns.
    """
    print("\n--- Training Isolation Forest ---")
    # Train only on majority class (legitimate transactions)
    X_legit = X_train  # SMOTE already applied; use full set for anomaly baseline
    model = IsolationForest(
        n_estimators=100,
        contamination=0.002,  # expected fraud rate ~0.2%
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_legit)
    print("Isolation Forest training complete.")
    return model


def train_decision_tree_rules(X_train, y_train, feature_names):
    """
    ADVANCED ADDITION: Shallow Decision Tree for rule extraction.
    Produces human-readable eligibility rules for credit risk strategy.
    This is what credit risk analysts actually use in production.
    """
    print("\n--- Training Decision Tree (Rule Extraction) ---")
    model = DecisionTreeClassifier(
        max_depth=4,  # shallow = interpretable rules
        class_weight="balanced",
        random_state=42,
        min_samples_leaf=100,
    )
    model.fit(X_train, y_train)
    print("Decision Tree training complete.")

    # Extract and print top decision rules
    print("\nTop fraud indicators (feature importances):")
    importances = pd.Series(
        model.feature_importances_, index=feature_names
    ).sort_values(ascending=False).head(10)
    for feat, imp in importances.items():
        print(f"  {feat}: {imp:.4f}")

    return model


def save_models(models: dict):
    """Save all trained models to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    for name, model in models.items():
        path = f"{MODELS_DIR}/{name}.pkl"
        joblib.dump(model, path)
        print(f"Saved: {path}")


def main():
    print("=" * 60)
    print("FRAUD DETECTION TRAINING PIPELINE")
    print("=" * 60)

    # Load and explore data
    df = load_data(DATA_PATH)
    print("\n--- Dataset Statistics ---")
    explore_data(df)

    # Preprocess
    print("\n--- Preprocessing ---")
    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    feature_names = [col for col in df.columns if col != "Class"]

    # Train all models
    lr_model = train_logistic_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    iso_model = train_isolation_forest(X_train)
    dt_model = train_decision_tree_rules(X_train, y_train, feature_names)

    # Quick evaluation on test set
    print("\n--- Quick Evaluation on Test Set ---")
    for name, model in [("Logistic Regression", lr_model), ("Random Forest", rf_model)]:
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        print(f"\n{name} (AUC: {auc:.4f}):")
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    # Isolation Forest outputs -1 (anomaly) or 1 (normal); convert to 0/1
    iso_preds_raw = iso_model.predict(X_test)
    iso_preds = np.where(iso_preds_raw == -1, 1, 0)
    print("\nIsolation Forest:")
    print(classification_report(y_test, iso_preds, target_names=["Legit", "Fraud"]))

    # Save everything
    print("\n--- Saving Models ---")
    save_models({
        "logistic_regression": lr_model,
        "random_forest": rf_model,
        "isolation_forest": iso_model,
        "decision_tree_rules": dt_model,
    })

    # Save test set for evaluate.py
    os.makedirs("data", exist_ok=True)
    X_test_df = pd.DataFrame(X_test, columns=feature_names)
    X_test_df["Class"] = y_test.values
    X_test_df.to_csv("data/test_set.csv", index=False)
    print("Test set saved to data/test_set.csv")

    print("\n Training complete. Run `python evaluate.py` for full analysis.")


if __name__ == "__main__":
    main()
