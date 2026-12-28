import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CAT_COLS, NUM_COLS, add_features

DATA_PATH = "data/transactions.csv"
MODEL_PATH = "model/fraud_model.pkl"
METRICS_PATH = "model/model_metrics.json"


def build_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def find_best_threshold(y_true, proba):
    """Select the probability threshold that maximizes F1 on validation data."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-9)
    best_idx = int(np.argmax(f1_scores[:-1]))
    return float(thresholds[best_idx])


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}'. "
            "Download the PaySim Mobile Money Fraud dataset (PS_20174392719_1491204439457_log.csv), "
            "save it as data/transactions.csv, and re-run train.py."
        )

    print("1. Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()
    print(f"Rows: {len(df):,} | Fraud rows: {int(df['isFraud'].sum()):,} ({df['isFraud'].mean()*100:.4f}%)")

    X = add_features(df)
    y = df["isFraud"]

    # 3-way stratified split: 70% Train / 15% Validation / 15% Test
    # IMPORTANT: Validation is used to tune the threshold so the Test set stays 100% unseen.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1765, stratify=y_train_val, random_state=42
    )
    print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    candidates = {
        "Logistic Regression (Balanced)": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "Decision Tree (Balanced)": DecisionTreeClassifier(
            class_weight="balanced", max_depth=8, random_state=42
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            class_weight="balanced", n_estimators=100, max_depth=12, n_jobs=-1, random_state=42
        ),
    }

    best_name = None
    best_model = None
    best_threshold = 0.5
    best_val_f1 = -1.0
    comparison = []

    for name, clf in candidates.items():
        print(f"\n2. Training {name}...")
        pipe = Pipeline([
            ("pre", build_preprocessor()),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)

        val_proba = pipe.predict_proba(X_val)[:, 1]
        thr = find_best_threshold(y_val, val_proba)
        val_pred = (val_proba >= thr).astype(int)

        val_f1 = f1_score(y_val, val_pred, zero_division=0)
        val_roc = roc_auc_score(y_val, val_proba)
        val_pr = average_precision_score(y_val, val_proba)

        comparison.append({
            "model": name,
            "val_threshold": round(thr, 4),
            "val_precision": round(float(precision_score(y_val, val_pred, zero_division=0)), 4),
            "val_recall": round(float(recall_score(y_val, val_pred, zero_division=0)), 4),
            "val_f1": round(float(val_f1), 4),
            "val_roc_auc": round(float(val_roc), 4),
            "val_pr_auc": round(float(val_pr), 4),
        })
        print(f"   Val ROC-AUC: {val_roc:.4f} | Val PR-AUC: {val_pr:.4f} | Val F1: {val_f1:.4f} @ thr={thr:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_name = name
            best_model = pipe
            best_threshold = thr

    print(f"\n3. Final Evaluation on UNSEEN Test Set — Selected: {best_name}")
    test_proba = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_threshold).astype(int)

    metrics = {
        "selected_model": best_name,
        "threshold": round(best_threshold, 6),
        "test_accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
        "test_precision_fraud": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
        "test_recall_fraud": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
        "test_f1_fraud": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_proba)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, test_proba)), 4),
        "confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
        "validation_comparison": comparison,
    }

    print(confusion_matrix(y_test, test_pred))
    print(classification_report(y_test, test_pred, target_names=["Legitimate", "Fraud"], digits=4))

    os.makedirs("model", exist_ok=True)
    joblib.dump({"model": best_model, "threshold": best_threshold}, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
