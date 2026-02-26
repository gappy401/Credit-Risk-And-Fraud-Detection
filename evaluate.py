"""
evaluate.py
Full model evaluation, comparison, and visualization.
Produces charts suitable for a portfolio/GitHub README.
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    average_precision_score,
)
import os

MODELS_DIR = "models"
OUTPUT_DIR = "outputs"


def load_models_and_data():
    """Load all saved models and test set."""
    print("Loading models...")
    lr = joblib.load(f"{MODELS_DIR}/logistic_regression.pkl")
    rf = joblib.load(f"{MODELS_DIR}/random_forest.pkl")
    iso = joblib.load(f"{MODELS_DIR}/isolation_forest.pkl")
    dt = joblib.load(f"{MODELS_DIR}/decision_tree_rules.pkl")

    print("Loading test set...")
    test_df = pd.read_csv("data/test_set.csv")
    y_test = test_df["Class"]
    X_test = test_df.drop("Class", axis=1)

    return lr, rf, iso, dt, X_test, y_test


def ensemble_predict(lr, rf, iso, X_test, threshold=0.4):
    """
    ADVANCED: Ensemble voting across all three models.
    A transaction is flagged if 2 or more models flag it.
    """
    # Supervised model probabilities
    lr_prob = lr.predict_proba(X_test)[:, 1]
    rf_prob = rf.predict_proba(X_test)[:, 1]

    # Supervised predictions at threshold
    lr_pred = (lr_prob >= threshold).astype(int)
    rf_pred = (rf_prob >= threshold).astype(int)

    # Isolation Forest: -1 = anomaly (fraud), 1 = normal
    iso_raw = iso.predict(X_test)
    iso_pred = np.where(iso_raw == -1, 1, 0)

    # Ensemble: majority vote (2 out of 3)
    ensemble_votes = lr_pred + rf_pred + iso_pred
    ensemble_pred = (ensemble_votes >= 2).astype(int)

    # Ensemble probability = average of supervised models
    ensemble_prob = (lr_prob + rf_prob) / 2

    return ensemble_pred, ensemble_prob, lr_pred, rf_pred, iso_pred, lr_prob, rf_prob


def plot_roc_curves(y_test, lr_prob, rf_prob, ensemble_prob):
    """Plot ROC curves for all models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold")

    # ROC Curves
    ax1 = axes[0]
    for name, prob in [
        ("Logistic Regression", lr_prob),
        ("Random Forest", rf_prob),
        ("Ensemble", ensemble_prob),
    ]:
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax1.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=2)

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    ax1.set_xlabel("False Positive Rate", fontsize=12)
    ax1.set_ylabel("True Positive Rate (Recall)", fontsize=12)
    ax1.set_title("ROC Curve", fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Precision-Recall Curves (more informative for imbalanced data)
    ax2 = axes[1]
    for name, prob in [
        ("Logistic Regression", lr_prob),
        ("Random Forest", rf_prob),
        ("Ensemble", ensemble_prob),
    ]:
        precision, recall, _ = precision_recall_curve(y_test, prob)
        ap = average_precision_score(y_test, prob)
        ax2.plot(recall, precision, label=f"{name} (AP={ap:.3f})", linewidth=2)

    ax2.set_xlabel("Recall", fontsize=12)
    ax2.set_ylabel("Precision", fontsize=12)
    ax2.set_title("Precision-Recall Curve\n(Better metric for imbalanced data)", fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(f"{OUTPUT_DIR}/roc_pr_curves.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_DIR}/roc_pr_curves.png")
    plt.close()


def plot_confusion_matrices(y_test, lr_pred, rf_pred, ensemble_pred, iso_pred):
    """Plot confusion matrices for all models side by side."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle("Confusion Matrices", fontsize=16, fontweight="bold")

    models = [
        ("Logistic Regression", lr_pred),
        ("Random Forest", rf_pred),
        ("Isolation Forest", iso_pred),
        ("Ensemble (All 3)", ensemble_pred),
    ]

    for ax, (name, preds) in zip(axes, models):
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Legit", "Fraud"],
            yticklabels=["Legit", "Fraud"],
        )
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrices.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_DIR}/confusion_matrices.png")
    plt.close()


def plot_feature_importance(rf_model, feature_names):
    """
    ADVANCED: Feature importance for executive risk reporting.
    Shows which transaction features most strongly predict fraud.
    """
    importances = pd.Series(
        rf_model.feature_importances_, index=feature_names
    ).sort_values(ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#c0392b" if i >= len(importances) - 5 else "#2980b9"
              for i in range(len(importances))]
    importances.plot(kind="barh", ax=ax, color=colors)
    ax.set_title(
        "Top 15 Fraud Indicators (Random Forest Feature Importance)\n"
        "Red = Top 5 Risk Drivers",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_DIR}/feature_importance.png")
    plt.close()


def plot_threshold_analysis(y_test, rf_prob):
    """
    ADVANCED: Threshold tuning analysis.
    Shows how precision/recall tradeoff changes with threshold.
    Critical for credit risk: we tune to maximize recall (catch more fraud).
    """
    thresholds = np.arange(0.1, 0.9, 0.05)
    precisions, recalls, f1s = [], [], []

    for t in thresholds:
        preds = (rf_prob >= t).astype(int)
        from sklearn.metrics import precision_score, recall_score, f1_score
        precisions.append(precision_score(y_test, preds, zero_division=0))
        recalls.append(recall_score(y_test, preds, zero_division=0))
        f1s.append(f1_score(y_test, preds, zero_division=0))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(thresholds, precisions, label="Precision", linewidth=2, color="#2ecc71")
    ax.plot(thresholds, recalls, label="Recall", linewidth=2, color="#e74c3c")
    ax.plot(thresholds, f1s, label="F1 Score", linewidth=2, color="#3498db", linestyle="--")

    # Mark optimal threshold (best F1)
    best_t = thresholds[np.argmax(f1s)]
    ax.axvline(x=best_t, color="orange", linestyle=":", linewidth=2,
               label=f"Best F1 Threshold = {best_t:.2f}")

    ax.set_xlabel("Decision Threshold", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(
        "Threshold Tuning Analysis (Random Forest)\n"
        "Lower threshold = higher recall (catch more fraud) at cost of precision",
        fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/threshold_analysis.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_DIR}/threshold_analysis.png")
    plt.close()

    return best_t


def print_summary_table(y_test, lr_pred, rf_pred, iso_pred, ensemble_pred,
                         lr_prob, rf_prob, ensemble_prob):
    """Print final summary comparison table."""
    from sklearn.metrics import precision_score, recall_score, f1_score

    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE SUMMARY")
    print("=" * 70)
    print(f"{'Model':<25} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC-ROC':>10}")
    print("-" * 70)

    results = [
        ("Logistic Regression", lr_pred, lr_prob),
        ("Random Forest", rf_pred, rf_prob),
        ("Isolation Forest", iso_pred, None),
        ("Ensemble (All 3)", ensemble_pred, ensemble_prob),
    ]

    for name, preds, prob in results:
        p = precision_score(y_test, preds, zero_division=0)
        r = recall_score(y_test, preds, zero_division=0)
        f = f1_score(y_test, preds, zero_division=0)
        auc = roc_auc_score(y_test, prob) if prob is not None else "N/A"
        auc_str = f"{auc:.4f}" if isinstance(auc, float) else auc
        print(f"{name:<25} {p:>10.4f} {r:>10.4f} {f:>10.4f} {auc_str:>10}")

    print("=" * 70)
    print("\nNote: Recall is the primary metric for fraud detection.")
    print("Missing a fraud (false negative) is more costly than a false alarm.")


def main():
    print("=" * 60)
    print("FRAUD DETECTION EVALUATION PIPELINE")
    print("=" * 60)

    lr, rf, iso, dt, X_test, y_test = load_models_and_data()
    feature_names = X_test.columns.tolist()

    print("\nRunning ensemble predictions...")
    (ensemble_pred, ensemble_prob,
     lr_pred, rf_pred, iso_pred,
     lr_prob, rf_prob) = ensemble_predict(lr, rf, iso, X_test)

    print("\nGenerating charts...")
    plot_roc_curves(y_test, lr_prob, rf_prob, ensemble_prob)
    plot_confusion_matrices(y_test, lr_pred, rf_pred, ensemble_pred, iso_pred)
    plot_feature_importance(rf, feature_names)
    best_threshold = plot_threshold_analysis(y_test, rf_prob)
    print(f"\nOptimal threshold for recall: {best_threshold:.2f}")

    print_summary_table(
        y_test, lr_pred, rf_pred, iso_pred, ensemble_pred,
        lr_prob, rf_prob, ensemble_prob
    )

    print(f"\nAll charts saved to {OUTPUT_DIR}/")
    print("Evaluation complete.")


if __name__ == "__main__":
    main()
