"""
tests/test_models.py
Unit tests for the fraud detection pipeline.
Run with: python -m pytest tests/
"""

import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestPreprocessing:
    """Tests for the data preprocessing pipeline."""

    def test_smote_balances_classes(self):
        """After SMOTE, classes should be roughly equal."""
        from collections import Counter
        # Simulate imbalanced data
        np.random.seed(42)
        X = np.random.randn(1000, 10)
        y = np.array([0] * 990 + [1] * 10)  # 1% fraud

        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X, y)

        counts = Counter(y_res)
        assert counts[0] == counts[1], "SMOTE should balance classes"

    def test_scaler_transforms_correctly(self):
        """StandardScaler should produce zero mean, unit variance."""
        from sklearn.preprocessing import StandardScaler
        X = np.array([[100, 200], [200, 400], [300, 600]], dtype=float)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        assert abs(X_scaled.mean()) < 1e-10, "Scaled mean should be ~0"
        assert abs(X_scaled.std() - 1.0) < 0.1, "Scaled std should be ~1"


class TestModels:
    """Tests for model predictions."""

    def test_logistic_regression_outputs_probability(self):
        """LR should output probabilities between 0 and 1."""
        from sklearn.linear_model import LogisticRegression
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        model = LogisticRegression(max_iter=200).fit(X, y)
        probs = model.predict_proba(X[:5])[:, 1]
        assert all(0 <= p <= 1 for p in probs), "Probabilities must be in [0, 1]"

    def test_isolation_forest_flags_outliers(self):
        """Isolation Forest should flag extreme outliers."""
        from sklearn.ensemble import IsolationForest
        np.random.seed(42)
        X_normal = np.random.randn(100, 5)
        X_outlier = np.array([[100, 100, 100, 100, 100]])  # extreme outlier
        model = IsolationForest(contamination=0.05, random_state=42).fit(X_normal)
        pred = model.predict(X_outlier)
        assert pred[0] == -1, "Extreme outlier should be flagged as anomaly"

    def test_ensemble_majority_vote(self):
        """Ensemble should flag when 2+ models agree."""
        votes_all_fraud = [1, 1, 1]
        votes_majority = [1, 1, 0]
        votes_minority = [1, 0, 0]
        votes_none = [0, 0, 0]

        def ensemble(votes, threshold=2):
            return int(sum(votes) >= threshold)

        assert ensemble(votes_all_fraud) == 1
        assert ensemble(votes_majority) == 1
        assert ensemble(votes_minority) == 0
        assert ensemble(votes_none) == 0


class TestRiskTiers:
    """Tests for risk tier classification."""

    def test_risk_tiers_cover_all_probabilities(self):
        """Every probability value should map to a valid tier."""
        def get_tier(p):
            if p >= 0.75: return "HIGH"
            elif p >= 0.40: return "MEDIUM"
            elif p >= 0.15: return "LOW"
            else: return "MINIMAL"

        valid_tiers = {"HIGH", "MEDIUM", "LOW", "MINIMAL"}
        for p in [0.0, 0.10, 0.15, 0.40, 0.75, 1.0]:
            assert get_tier(p) in valid_tiers

    def test_high_probability_is_high_risk(self):
        """Probability >= 0.75 should always be HIGH risk."""
        def get_tier(p):
            if p >= 0.75: return "HIGH"
            elif p >= 0.40: return "MEDIUM"
            elif p >= 0.15: return "LOW"
            else: return "MINIMAL"

        assert get_tier(0.90) == "HIGH"
        assert get_tier(0.75) == "HIGH"
        assert get_tier(0.74) == "MEDIUM"
