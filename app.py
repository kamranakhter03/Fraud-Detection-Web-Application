import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import add_features

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "fraud_model.pkl")

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
THRESHOLD = float(bundle["threshold"])
MODEL_NAME = bundle.get("model_name", "Random Forest (Balanced)")

NUM_FIELDS = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]


def predict_one(data):
    tx_type = str(data.get("type", "")).strip().upper()
    if tx_type not in TYPES:
        raise ValueError(f"Invalid transaction type '{tx_type}'. Choose from: {', '.join(TYPES)}.")

    row = {"type": tx_type}
    for field in NUM_FIELDS:
        raw_val = data.get(field)
        if raw_val is None or str(raw_val).strip() == "":
            raise ValueError(f"Missing value for '{field}'.")
        val = float(raw_val)
        if val < 0:
            raise ValueError(f"'{field}' cannot be negative.")
        row[field] = val

    features_df = add_features(pd.DataFrame([row]))
    prob = float(model.predict_proba(features_df)[0, 1])
    is_fraud = int(prob >= THRESHOLD)

    if is_fraud or prob >= 0.85:
        risk_level = "High"
    elif prob >= 0.45:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "type": tx_type,
        "fraud_probability": round(prob, 4),
        "fraud_percent": round(prob * 100, 2),
        "threshold": round(THRESHOLD, 4),
        "is_fraud": is_fraud,
        "prediction": "Fraudulent Transaction" if is_fraud else "Legitimate Transaction",
        "risk_level": risk_level,
        "error_balance_orig": round(float(features_df["errorBalanceOrig"].iloc[0]), 2),
        "error_balance_dest": round(float(features_df["errorBalanceDest"].iloc[0]), 2),
    }


@app.route("/")
def home():
    return render_template("index.html", types=TYPES, form={}, result=None, error=None)


@app.route("/predict", methods=["POST"])
def predict():
    if request.is_json:
        try:
            payload = request.get_json(silent=True) or {}
            return jsonify(predict_one(payload))
        except (KeyError, ValueError, TypeError) as exc:
            return jsonify({"error": f"Invalid input: {exc}"}), 400

    try:
        result = predict_one(request.form)
        error = None
    except (KeyError, ValueError, TypeError) as exc:
        result = None
        error = f"Invalid input: {exc}"
    return render_template("index.html", types=TYPES, form=request.form, result=result, error=error)


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": True,
        "model_name": MODEL_NAME,
        "threshold": round(THRESHOLD, 4),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG", "0") == "1")
