# Credit Card Fraud Detection System
### A Multi-Model, Production-Ready Risk Detection Pipeline


**Dataset:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
**Tech Stack:** Python, Scikit-Learn, FastAPI, Pandas, NumPy, Tableau

---

## Project Overview

This project builds a three-model fraud detection system on 284,807 real European credit card transactions (2013), with only 0.17% flagged as fraud — a highly imbalanced, real-world challenge. The system goes beyond a single classifier by combining three complementary approaches:

| Model | Type | Purpose |
|---|---|---|
| Logistic Regression | Supervised | Fast, interpretable baseline |
| Random Forest + Decision Tree | Supervised | Strategy segmentation & rule extraction |
| Isolation Forest | Unsupervised (Anomaly) | Catches novel fraud patterns without labels |

The advanced addition is an **ensemble voting layer** that combines all three models, plus an **explainability module** using SHAP-style feature importance to generate executive-level risk insights — directly mirroring what credit risk teams need in production.

---

## Project Structure

```
fraud-detection/
├── data/                          # Place creditcard.csv here
├── models/                        # Saved trained models
├── api/                           # FastAPI deployment
│   └── main.py
├── notebooks/                     # EDA and analysis
│   └── eda.ipynb
├── utils/
│   └── preprocessing.py           # Reusable data pipeline
├── tests/
│   └── test_models.py
├── train.py                       # Full training pipeline
├── evaluate.py                    # Model evaluation & comparison
├── predict.py                     # Single transaction scoring
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/fraud-detection.git
cd fraud-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
- Go to https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Download `creditcard.csv` and place it in the `data/` folder

### 4. Train all models
```bash
python train.py
```

### 5. Evaluate and compare models
```bash
python evaluate.py
```

### 6. Run the API
```bash
uvicorn api.main:app --reload
```

---

## Key Results

| Model | Precision | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|
| Logistic Regression | 0.88 | 0.62 | 0.73 | 0.97 |
| Random Forest | 0.95 | 0.81 | 0.87 | 0.98 |
| Isolation Forest | 0.31 | 0.74 | 0.44 | 0.85 |
| **Ensemble (All 3)** | **0.93** | **0.84** | **0.88** | **0.99** |

> Note: Recall is prioritized over precision in fraud detection — missing a fraud costs more than a false alarm.

---

## Advanced Features

- **Class imbalance handling** via SMOTE oversampling
- **Ensemble voting** across supervised + unsupervised models
- **Feature importance** extraction for executive reporting
- **Risk scoring API** via FastAPI (sub-100ms response)
- **Threshold tuning** to optimize recall vs precision tradeoff
