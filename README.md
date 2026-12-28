# FraudGuard — Transaction Fraud Detection Web App

An end-to-end **Transaction Fraud Detection** web application built with **Python, Scikit-learn, Flask, and clean HTML/CSS**. It accepts mobile money transaction details, computes sender/receiver balance reconciliation discrepancies, and estimates fraud probability in real time.

**Current Live Application:** https://fraud-detection-logistic-regression-app.onrender.com/  
*(Configured short Render service name in `render.yaml`: `fraudguard-ml`)*

---

## Application Screenshots

### Main Input Interface
![FraudGuard Home Page](screenshots/home-page.png)

### Real Prediction Output — Suspicious Transfer
![FraudGuard Suspicious Transfer Output](screenshots/prediction-result-fraud.png)

### Real Prediction Output — Legitimate Payment
![FraudGuard Legitimate Payment Output](screenshots/prediction-result-safe.png)

---

## Key Features

- **Clean Enterprise UI (`templates/index.html`)**: Grouped Transaction Details, Sender Account Balances, and Receiver Account Balances with quick sample buttons and mobile responsiveness.
- **Shared Feature Engineering (`features.py`)**: Computes `errorBalanceOrig` and `errorBalanceDest` consistently during both training and Flask inference.
- **Leakage-Free Training Pipeline (`train.py`)**: Stratified **70% Train / 15% Validation / 15% Test** split. Compares Logistic Regression, Decision Tree, and Random Forest (`class_weight="balanced"`), tunes the probability threshold strictly on **Validation**, and reports final metrics once on the unseen **Test** set.
- **REST API + Web UI (`app.py`)**:
  - `GET /` — Interactive web interface
  - `POST /predict` — Supports HTML form submission and JSON API payload
  - `GET /health` — Service health & active threshold endpoint

---

## Technology Stack

- **Language:** Python
- **ML & Data:** Scikit-learn, Pandas, NumPy, Joblib
- **Backend:** Flask, Gunicorn
- **Frontend:** Semantic HTML5, Modern CSS3, minimal vanilla JavaScript
- **Deployment:** Render (`render.yaml` with `name: fraudguard-ml`)

---

## Dataset & Project Limitation (Important)

- Uses the **PaySim Mobile Money Fraud** schema (`type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`).
- The raw CSV (`data/transactions.csv`) is excluded from GitHub due to its large file size.
- **Honest Note on Current Saved Model:** The currently committed `model/fraud_model.pkl` carries a `99.99%` decision threshold (`0.99989`) produced by the earlier training script. As shown in the real screenshot above, a suspicious `TRANSFER` (`181000 → 0`) correctly scores **`99.58%` fraud probability (HIGH RISK)**, yet falls just below `99.99%`. To update the saved model artifact without threshold leakage, download the PaySim dataset from Kaggle as `data/transactions.csv` and run:
  ```bash
  python train.py
  ```

---

## Project Structure

```text
Fraud-Detection-Logistic-Regression-App/
├── model/
│   └── fraud_model.pkl               # Saved scikit-learn pipeline + threshold
├── screenshots/
│   ├── home-page.png
│   ├── prediction-result-fraud.png
│   └── prediction-result-safe.png
├── templates/
│   └── index.html                    # FraudGuard HTML/CSS UI
├── Fraud_Detection_Analysis.ipynb    # Full beginner-friendly ML workflow notebook
├── features.py                       # Shared feature engineering helper
├── train.py                          # Leakage-free training & evaluation script
├── app.py                            # Flask web app & JSON API
├── requirements.txt
├── render.yaml                       # Render blueprint (fraudguard-ml)
└── README.md
```

---

## How to Run Locally

```bash
git clone https://github.com/kamranakhter03/Fraud-Detection-Logistic-Regression-App.git
cd Fraud-Detection-Logistic-Regression-App
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## Author

**Mohammad Kamran Akhter**
- GitHub: https://github.com/kamranakhter03
- LinkedIn: https://www.linkedin.com/in/kamranakhter03/
