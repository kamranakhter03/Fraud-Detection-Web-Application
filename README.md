# Transaction Fraud Detection — Machine Learning Web App

An end-to-end **Transaction Fraud Detection** system built with **Python, Scikit-learn, Flask, and HTML/CSS**. It predicts whether a mobile money transaction is **Legitimate** or **Fraudulent**, returns a calibrated fraud probability, risk level, and sender/receiver balance reconciliation errors.

**Live Application:** https://fraud-detection-logistic-regression-app.onrender.com/

---

## Key Features

- **Shared Feature Engineering (`features.py`)**: Computes `errorBalanceOrig` and `errorBalanceDest` consistently in both training and production inference.
- **Leakage-Free Training Pipeline (`train.py`)**: Uses a stratified **70% Train / 15% Validation / 15% Test** split. Compares Logistic Regression, Decision Tree, and Random Forest (all with `class_weight="balanced"`), tunes the probability threshold strictly on **Validation**, and reports final metrics once on the unseen **Test** set.
- **Clean REST API + Web UI (`app.py`, `templates/index.html`)**:
  - `GET /` — Responsive web interface with quick test samples and balance-error insights
  - `POST /predict` — Accepts either HTML form data or JSON payload
  - `GET /health` — Health check endpoint
- **Production Deployment Config**: Includes `render.yaml` and `gunicorn` in `requirements.txt`.

---

## Project Structure

```text
Fraud-Detection-Logistic-Regression-App/
├── model/
│   └── fraud_model.pkl               # Saved scikit-learn pipeline + threshold
├── templates/
│   └── index.html                    # Responsive modern HTML/CSS UI
├── Documentation/                    # Project reference notes
├── Fraud_Detection_Analysis.ipynb    # Full beginner-friendly ML workflow notebook
├── features.py                       # Shared feature engineering helper
├── train.py                          # Leakage-free training & evaluation script
├── app.py                            # Flask web app & JSON API
├── requirements.txt                  # Python dependencies
├── render.yaml                       # Render deployment blueprint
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

## Retraining the Model

The PaySim mobile money dataset (`PS_20174392719_1491204439457_log.csv` on Kaggle) is excluded from GitHub due to its large size. To retrain with the improved leakage-free pipeline:

1. Download the dataset and save it as `data/transactions.csv`.
2. Run:
   ```bash
   python train.py
   ```
3. This generates `model/fraud_model.pkl` and `model/model_metrics.json`.

---

## API Example

```bash
curl -X POST http://127.0.0.1:5000/predict \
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

**Mohammad Kamran Akhter**
- GitHub: https://github.com/kamranakhter03
- LinkedIn: https://www.linkedin.com/in/kamranakhter03/
