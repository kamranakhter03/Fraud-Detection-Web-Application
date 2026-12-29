# Fraud Detection Web Application

<p align="justify">A real-time <strong>Mobile Money Transaction Fraud Detection</strong> web application built with <strong>Python, Scikit-learn, Flask, HTML, and CSS</strong>. Every step of the machine learning workflow — from inspecting all 6.36 million raw PaySim transactions to model comparison, threshold tuning, and deployment — is documented and executed inside <code>Fraud_Detection_Analysis.ipynb</code>.</p>

> **Live Demo:** [https://fraud-detect-app.onrender.com](https://fraud-detect-app.onrender.com)

---

## Application Screenshots

### Main Interface
![Fraud Detection Web Application Home](screenshots/home-page.png)

### Example 1 — Risky Transfer (`99.93%` Fraud Detected)
![Fraud Detection Risky Transfer Output](screenshots/prediction-result-fraud.png)

### Example 2 — Safe Payment (`2.17%` Low Risk)
![Fraud Detection Safe Payment Output](screenshots/prediction-result-safe.png)

---

## Problem Statement

<p align="justify">Online and mobile money fraud causes serious financial losses for customers and payment providers. Because fraudulent transactions make up only <strong>0.1291%</strong> of all records in the PaySim dataset, simple accuracy is misleading — predicting "Legitimate" for every transaction would still achieve 99.87% accuracy while catching zero fraud. The goal of this project is to build a reliable, leakage-free machine learning pipeline and wrap it in a clean, user-friendly web application.</p>

---

## Objectives

- Audit and inspect all **6,362,620** raw transactions before modeling.
- Understand how fraud behaves across payment types, transaction amounts, account balances, and hours of the day.
- Engineer meaningful balance-reconciliation features shared identically between training and production (`features.py`).
- Handle extreme class imbalance properly with a strict **Train (60%) / Validation (20%) / Test (20%)** stratified split.
- Compare multiple classification algorithms using **Precision, Recall, F1-Score, ROC-AUC, and PR-AUC** (never accuracy alone).
- Serve the selected model inside a responsive Flask application with a live REST API (`POST /predict`).

---

## Dataset Overview

- **Source:** PaySim synthetic mobile money dataset (excluded from GitHub due to its 493 MB size; place at `data/transactions.csv` to retrain).
- **Shape:** `6,362,620` rows × `11` columns
- **Missing Values:** `0` | **Exact Duplicates:** `0` | **Negative Values:** `0` | **Infinite Values:** `0`
- **Class Distribution:**
  - Legitimate (`0`): **`6,354,407`** (`99.8709%`)
  - Fraud (`1`): **`8,213`** (`0.1291%`) — roughly **1 fraud per 774 legitimate transactions**

---

## Key EDA Findings

![Class Imbalance](screenshots/eda-class-imbalance.png)

![Fraud Rate by Transaction Type](screenshots/eda-transaction-types.png)

![Transaction Amount Distribution](screenshots/eda-amount-distribution.png)

![Correlation Heatmap](screenshots/eda-correlation.png)

- **100% of fraud occurs in only two transaction types:** `TRANSFER` (4,097 cases, 0.769% rate) and `CASH_OUT` (4,116 cases, 0.184% rate). `PAYMENT`, `CASH_IN`, and `DEBIT` have **zero** fraud cases in this dataset.
- The built-in legacy rule flag (`isFlaggedFraud`) only caught **16 out of 8,213** fraud cases (0.19% recall).
- **Outlier Analysis:** Large transaction amounts appear as IQR statistical outliers, but thousands of genuine fraud cases sit inside those extreme values — so they were intentionally **retained** rather than dropped.
- **Zero-Amount Transactions:** All 16 zero-amount records are labeled as fraud (`isFraud == 1`) and were retained.
- **Time Pattern:** Overall traffic drops overnight (hours 0–7), while the **fraud rate spikes** during those quiet hours.

---

## Data Cleaning & Feature Engineering

- **Dropped non-modeling columns:** `nameOrig`, `nameDest` (high-cardinality account IDs), `isFlaggedFraud` (weak legacy downstream flag), and `step` (simulation hour index, not practical for real-time user input).
- **Engineered features (`features.py`):**
  - `errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg`
  - `errorBalanceDest = oldbalanceDest + amount - newbalanceDest`
- **Preprocessing (`ColumnTransformer` inside `Pipeline`):** `StandardScaler` on the 7 numeric features + `OneHotEncoder(handle_unknown="ignore")` on `type`, fitted **strictly on training data only**.

---

## Model Training, Comparison & Selection

All 4 classifiers used `class_weight="balanced"` and were compared on the **Validation set (1,272,524 rows)** using validation-tuned probability thresholds (never touching the test set).

![Model Comparison](screenshots/model-comparison.png)

| Model | Val Threshold | Val Accuracy | Val Precision (Fraud) | Val Recall (Fraud) | Val F1 (Fraud) | Val ROC-AUC | Val PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (Balanced)** | **0.8466** | **100.00%** | **100.00%** | **99.82%** | **99.91%** | **1.0000** | **0.9996** |
| HistGradientBoosting (Balanced) | 0.9851 | 100.00% | 100.00% | 99.82% | 99.91% | 1.0000 | 0.9994 |
| Decision Tree (Balanced) | 0.9998 | 100.00% | 99.94% | 99.57% | 99.76% | 0.9996 | 0.9985 |
| Logistic Regression (Balanced) | 0.9999 | 99.91% | 75.57% | 48.78% | 59.29% | 0.9889 | 0.5700 |

### Final Selected Model: `Random Forest (Balanced)` (Threshold: `0.846552`)

<p align="justify"><strong>Why selected:</strong> The earlier Logistic Regression baseline only achieved <strong>48.78% Fraud Recall</strong> (missing more than half of fraud cases). <strong>Random Forest (Balanced)</strong> achieved the highest Validation F1-Score (<strong>99.91%</strong>) and highest PR-AUC (<strong>0.9996</strong>) while producing a compact <strong>319.5 KB</strong> model artifact ideal for fast cloud deployment.</p>

---

## Independent Unseen Test Set Results (1,272,524 Rows)

![Model Evaluation](screenshots/model-evaluation.png)

| Metric | Result |
|---|---:|
| Test Accuracy | **99.9994%** |
| Test Precision (Fraud) | **100.00%** |
| Test Recall (Fraud) | **99.51%** |
| Test F1-Score (Fraud) | **99.76%** |
| Test ROC-AUC | **0.9999** |
| Test PR-AUC | **0.9988** |

**Confusion Matrix (1,272,524 Unseen Transactions):**
- Legitimate correctly cleared (True Negatives): **`1,270,881`**
- False alarms (False Positives): **`0`**
- Missed fraud (False Negatives): **`8`**
- Fraud caught (True Positives): **`1,635` / `1,643`**

> **Practical Caveat:** PaySim is a simulated dataset where balance-reconciliation errors separate fraud cleanly. In real-world banking systems, fraudsters adapt and data is noisier, so production models require continuous monitoring, velocity features, and regular retraining.

---

## Technology Stack

- **Language:** Python 3.12 (Render) / 3.15 (Local)
- **Data & ML:** Pandas, NumPy, SciPy, Scikit-learn `1.10.0`, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Backend & Server:** Flask, Gunicorn
- **Frontend:** HTML5, CSS3, minimal vanilla JavaScript
- **Notebook:** `Fraud_Detection_Analysis.ipynb` (112 executed cells)
- **Deployment:** Render (`render.yaml` → `fraud-detect-app`)

---

## Project Structure

```text
Fraud-Detection-Web-Application/
├── model/
│   ├── fraud_model.pkl               # Saved Random Forest pipeline (319.5 KB)
│   └── model_metrics.json            # Full validation & test metrics
├── screenshots/
│   ├── home-page.png
│   ├── prediction-result-fraud.png
│   ├── prediction-result-safe.png
│   ├── eda-class-imbalance.png
│   ├── eda-transaction-types.png
│   ├── eda-amount-distribution.png
│   ├── eda-correlation.png
│   ├── model-comparison.png
│   └── model-evaluation.png
├── templates/
│   └── index.html                    # Clean user-friendly web UI
├── Fraud_Detection_Analysis.ipynb    # Complete 112-cell executed notebook
├── features.py                       # Shared feature engineering logic
├── train.py                          # Training script
├── app.py                            # Flask web app & REST API
├── requirements.txt                  # Pinned dependencies (scikit-learn==1.10.0)
├── render.yaml                       # Render deployment blueprint
└── README.md
```

---

## How to Clone & Run Locally

```bash
git clone https://github.com/kamranakhter03/Fraud-Detection-Web-Application.git
cd Fraud-Detection-Web-Application
python -m venv .venv
.venv\Scripts\Activate.ps1   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## API Usage

- **Health check:** `GET /health`
- **Predict:** `POST /predict` (`Content-Type: application/json`)

```bash
curl -X POST https://fraud-detect-app.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "type": "TRANSFER",
    "amount": 181000,
    "oldbalanceOrg": 181000,
    "newbalanceOrig": 0,
    "oldbalanceDest": 0,
    "newbalanceDest": 0
  }'
```

---

## Author

**Developed By Er. Kamran Akhter**

- Portfolio: [https://kamranakhter03.vercel.app/](https://kamranakhter03.vercel.app/)
- GitHub: [https://github.com/kamranakhter03](https://github.com/kamranakhter03)
- LinkedIn: [https://www.linkedin.com/in/kamranakhter03/](https://www.linkedin.com/in/kamranakhter03/)
