# Fraud Detection Web Application

<p align="justify">A real-time <strong>Mobile Money Transaction Fraud Detection</strong> web application built with <strong>Python, Scikit-learn, Flask, HTML, and CSS</strong>. It analyzes payment type and sender/receiver account balances to estimate fraud risk and provides a clear, user-friendly summary with actionable guidance.</p>

> **Live Demo:** [https://fraud-detect-app.onrender.com](https://fraud-detect-app.onrender.com)

---

## Application Screenshots

### Main Interface
![Fraud Detection Web Application Home](screenshots/home-page.png)

### Example 1 — Risky Transfer Check
![Fraud Detection Risky Transfer Output](screenshots/prediction-result-fraud.png)

### Example 2 — Safe Payment Check
![Fraud Detection Safe Payment Output](screenshots/prediction-result-safe.png)

---

## Problem Statement

<p align="justify">Online and mobile money fraud causes serious financial losses for both customers and payment providers. Because fraudulent transactions make up only a tiny fraction of all payments, simple accuracy scores can be misleading. The goal of this project is to build a practical, easy-to-use tool that evaluates individual transactions using balance patterns and highlights suspicious activity clearly for everyday users.</p>

---

## Objectives

- Detect suspicious mobile money transactions using payment type and account balance details.
- Engineer meaningful balance-verification features that reveal when accounts do not reconcile.
- Provide a clean, responsive, non-technical web interface with instant risk scores and plain-English summaries.
- Expose a simple REST API endpoint (`POST /predict`) alongside the web interface.
- Keep training and inference consistent so the web app always uses the exact same feature pipeline as training.

---

## Project Workflow

```text
Transaction Input (6 Fields)
        ↓
Shared Feature Engineering (features.py)
  + Sender Balance Difference (errorBalanceOrig)
  + Receiver Balance Difference (errorBalanceDest)
        ↓
Preprocessing Pipeline (StandardScaler + OneHotEncoder)
        ↓
Saved Machine Learning Model (Logistic Regression, class_weight="balanced")
        ↓
Flask Web Application (app.py)
        ↓
Risk Gauge + Plain-English Dynamic Summary
```

---

## Dataset & Feature Engineering

<p align="justify">This project follows the <strong>PaySim Mobile Money Fraud</strong> dataset schema (excluded from GitHub due to large file size).</p>

### Input Features Used in the App
| Field | Description |
|---|---|
| `type` | Payment type (`PAYMENT`, `TRANSFER`, `CASH_OUT`, `DEBIT`, `CASH_IN`) |
| `amount` | Total amount sent in the transaction |
| `oldbalanceOrg` | Sender's account balance before sending |
| `newbalanceOrig` | Sender's account balance after sending |
| `oldbalanceDest` | Receiver's account balance before receiving |
| `newbalanceDest` | Receiver's account balance after receiving |

### Engineered Features (`features.py`)
- `errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg`
- `errorBalanceDest = oldbalanceDest + amount - newbalanceDest`

<p align="justify">If a sender's or receiver's updated balance does not match the transaction amount, the difference becomes non-zero — an important indicator of suspicious activity. Both <code>train.py</code> and <code>app.py</code> call the exact same <code>add_features()</code> function so there is no mismatch between training and prediction.</p>

---

## Key Features Implemented

- **User-Friendly Interface:** Clean dark fintech workspace designed for everyday users with no technical jargon, custom dropdown styling, and quick sample buttons (`Try Safe Example` / `Try Risky Example`).
- **Real-Time Risk Scoring:** Uses the saved scikit-learn pipeline (`model/fraud_model.pkl`) to compute real fraud probabilities, risk levels (`Low` / `Medium` / `High`), and balance differences.
- **Dynamic Plain-English Summary:** Automatically adapts its guidance to the actual prediction output — clearly identifying whether the sender's balance, receiver's balance, or both do not match the payment amount.
- **Input Validation & REST API:** Rejects missing or negative values cleanly and supports both HTML form submissions and JSON requests via `POST /predict`.
- **Health Check Endpoint:** `GET /health` confirms the backend and saved model are loaded properly.
- **Leakage-Free Training Pipeline (`train.py`):** Upgraded to a stratified **70% Train / 15% Validation / 15% Test** split comparing Logistic Regression, Decision Tree, and Random Forest, tuning the probability threshold strictly on the **validation set** before final test evaluation.

---

## Important Note on the Currently Saved Model

- The currently saved `model/fraud_model.pkl` carries a very strict `99.99%` (`0.99989`) alert threshold from the earlier training run.
- As seen in the risky transfer screenshot above, the model accurately assigns a **`99.58%` fraud risk score (`HIGH RISK`)** and detects the receiver balance mismatch (`181000.0`), while sitting just below `99.99%`.
- Because the raw PaySim CSV (`data/transactions.csv`) is not stored in this repository, the saved model file was intentionally preserved rather than replaced with synthetic data. To retrain with the upgraded leakage-free script, follow the steps under **Retraining the Model** below.

---

## Technology Stack

- **Language:** Python
- **Data & Machine Learning:** Pandas, NumPy, Scikit-learn, Joblib
- **Backend & Server:** Flask, Gunicorn
- **Frontend:** HTML5, CSS3
- **Notebook:** Jupyter (`Fraud_Detection_Analysis.ipynb`)
- **Deployment Ready:** Render Blueprint (`render.yaml`)

---

## Project Structure

```text
Fraud-Detection-Web-Application/
├── model/
│   └── fraud_model.pkl               # Saved scikit-learn pipeline + threshold
├── screenshots/
│   ├── home-page.png                 # Main application interface
│   ├── prediction-result-fraud.png   # Risky transfer example output
│   └── prediction-result-safe.png    # Safe payment example output
├── templates/
│   └── index.html                    # Responsive web application UI
├── Documentation/                    # Project reference notes
├── Fraud_Detection_Analysis.ipynb    # Structured ML workflow notebook
├── features.py                       # Shared feature engineering logic
├── train.py                          # Leakage-free training & evaluation script
├── app.py                            # Flask web app & REST API
├── requirements.txt                  # Python dependencies
├── render.yaml                       # Render deployment configuration
└── README.md
```

---

## How to Clone & Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/kamranakhter03/Fraud-Detection-Web-Application.git
cd Fraud-Detection-Web-Application
```

### 2. Create and activate a virtual environment (recommended)
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Start the Flask application
```bash
python app.py
```

### 5. Open in your browser
```text
http://127.0.0.1:5000
```

## Author

**Developed By Er. Kamran Akhter**

- Portfolio: [https://kamranakhter03.github.io/](https://kamranakhter03.github.io/)
- GitHub: [https://github.com/kamranakhter03](https://github.com/kamranakhter03)
- LinkedIn: [https://www.linkedin.com/in/kamranakhter03/](https://www.linkedin.com/in/kamranakhter03/)
