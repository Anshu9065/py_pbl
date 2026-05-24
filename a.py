#!/usr/bin/env python3
"""
==================================================================
         DIABETES RISK PREDICTION SYSTEM
   End-to-End ML Classification - Clinical Diagnostic Data
==================================================================

Mode 1 : Enter patient clinical values  -> Predict Diabetes Risk
Mode 2 : Batch predict from a CSV file  -> Get predictions for all rows
Mode 3 : Show model performance summary -> Accuracy, F1, AUC, etc.

Expected Output:
    0 : Non-Diabetic
    1 : Diabetic

Usage:
    python predict.py
"""

import os
import sys
import joblib
import warnings
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

warnings.filterwarnings("ignore")


# ==================================================================
# CUSTOM TRANSFORMER  (must be defined here so joblib can unpickle)
# ==================================================================

class IQRCapper(BaseEstimator, TransformerMixin):
    """
    Caps outliers at IQR-based lower and upper bounds.
    This class was used during model training and MUST be present
    here so that joblib can correctly unpickle the saved pipeline.
    """
    def __init__(self, factor=1.5):
        self.factor = factor
        self.lower_ = None
        self.upper_ = None

    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()
        q1  = X.quantile(0.25)
        q3  = X.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = (q1 - self.factor * iqr).values
        self.upper_ = (q3 + self.factor * iqr).values
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

# ==================================================================
# CONFIG
# ==================================================================

MODEL_PATH = os.path.join(
    os.path.expanduser("~"), "OneDrive", "Desktop", "pbl", "best_diabetes_model.pkl"
)

FEATURE_COLS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

LABEL_MAP = {0: "Non-Diabetic (0)", 1: "Diabetic (1)"}

BANNER = """
==================================================================
         DIABETES RISK PREDICTION SYSTEM
   Logistic Regression  |  KNN  |  SVM  -  Best Model Loaded
==================================================================
"""


# ==================================================================
# UTILITIES
# ==================================================================

def separator(char="-", width=66):
    print(char * width)


def print_header(title):
    separator("=")
    print("  " + title)
    separator("=")


def get_float(prompt, lo=None, hi=None, default=None):
    while True:
        raw = input("  " + prompt).strip()
        if raw == "" and default is not None:
            return float(default)
        try:
            val = float(raw)
            if lo is not None and val < lo:
                print("    Value must be >= " + str(lo) + ". Try again.")
                continue
            if hi is not None and val > hi:
                print("    Value must be <= " + str(hi) + ". Try again.")
                continue
            return val
        except ValueError:
            print("    Please enter a valid number.")


# ==================================================================
# MODEL LOADER
# ==================================================================

def train_model(dataset_path):
    """Train fresh model from CSV and return it."""
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import SelectKBest, mutual_info_classif
    from sklearn.svm import SVC

    print("\n  Training fresh model from dataset...")
    df   = pd.read_csv(dataset_path)
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for c in zero_cols:
        if c in df.columns:
            df[c] = df[c].replace(0, np.nan)

    X = df[FEATURE_COLS]
    y = df["Outcome"].astype(int)

    numeric_features = FEATURE_COLS
    k_best = min(6, len(FEATURE_COLS))

    base_prep = Pipeline([
        ("imputer",     SimpleImputer(strategy="median")),
        ("outlier_cap", IQRCapper(factor=1.5)),
    ])

    model = Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([
                ("base",   base_prep),
                ("scaler", StandardScaler()),
            ]), numeric_features)
        ])),
        ("select", SelectKBest(mutual_info_classif, k=k_best)),
        ("clf",    SVC(kernel="rbf", C=2.0, gamma="scale",
                       probability=True, class_weight="balanced", random_state=42))
    ])

    model.fit(X, y)
    print("  Model trained successfully!")
    return model


def load_model(path=MODEL_PATH):
    """Try loading saved model; if version mismatch, retrain from dataset."""
    resolved = os.path.abspath(path)

    if os.path.exists(resolved):
        try:
            model = joblib.load(resolved)
            return model
        except Exception as e:
            print("\n  WARNING: Could not load saved model due to sklearn version mismatch.")
            print("  Reason  : " + str(e)[:120])
            print("  Action  : Retraining from your dataset automatically...\n")

    # Ask for dataset to retrain
    dataset_path = input(
        "  Enter path to your diabetes CSV dataset to retrain: "
    ).strip().strip("'\"")

    if not os.path.exists(dataset_path):
        print("  ERROR: Dataset not found: " + dataset_path)
        sys.exit(1)

    model = train_model(dataset_path)

    # Save retrained model so future runs load instantly
    save = input("\n  Save retrained model to " + resolved + " ? [y/n]: ").strip().lower()
    if save == "y":
        os.makedirs(os.path.dirname(resolved), exist_ok=True)
        joblib.dump(model, resolved)
        print("  Saved: " + resolved)

    return model


# ==================================================================
# PREDICTION HELPERS
# ==================================================================

def predict_single(model, patient_dict):
    x = pd.DataFrame([patient_dict])[FEATURE_COLS]
    pred  = int(model.predict(x)[0])
    proba = float(model.predict_proba(x)[0][1]) if hasattr(model, "predict_proba") else None
    return pred, proba


def predict_batch(model, df):
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError("CSV is missing columns: " + str(missing))
    X      = df[FEATURE_COLS].copy()
    preds  = model.predict(X)
    probas = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else [None] * len(X)
    out    = df.copy()
    out["Predicted_Outcome"]    = preds
    out["Predicted_Label"]      = [LABEL_MAP[p] for p in preds]
    out["Diabetic_Probability"] = [round(p, 4) if p is not None else None for p in probas]
    return out


# ==================================================================
# MODE 1 - Single Patient Prediction
# ==================================================================

def mode_single_predict(model):
    print_header("MODE 1 - Predict Diabetes Risk for a Single Patient")
    print("\n  Enter the patient's clinical values below.")
    print("  Press [Enter] to use the default value shown in brackets.\n")
    separator()

    patient = {}
    patient["Pregnancies"]              = get_float("Pregnancies (number of times pregnant)      [default=1]   : ", 0,   20,    1)
    patient["Glucose"]                  = get_float("Glucose (plasma glucose conc., mg/dL)        [default=110] : ", 0,  300,  110)
    patient["BloodPressure"]            = get_float("Blood Pressure (diastolic, mm Hg)            [default=70]  : ", 0,  150,   70)
    patient["SkinThickness"]            = get_float("Skin Thickness (triceps skinfold, mm)        [default=20]  : ", 0,  100,   20)
    patient["Insulin"]                  = get_float("Insulin (2-hr serum insulin, uU/mL)          [default=80]  : ", 0,  900,   80)
    patient["BMI"]                      = get_float("BMI (body mass index, kg/m2)                 [default=25.0]: ", 0,   70, 25.0)
    patient["DiabetesPedigreeFunction"] = get_float("Diabetes Pedigree Function (0.0 - 2.5)       [default=0.35]: ", 0.0, 2.5, 0.35)
    patient["Age"]                      = get_float("Age (years)                                  [default=30]  : ", 1,  120,   30)

    separator()
    pred, proba = predict_single(model, patient)
    label  = LABEL_MAP[pred]
    status = "*** DIABETIC ***" if pred == 1 else "NON-DIABETIC - OK"

    print("\n  " + "=" * 50)
    print("  PREDICTION RESULT")
    print("  " + "=" * 50)
    print("  Outcome : " + label)
    print("  Status  : " + status)
    if proba is not None:
        filled = int(proba * 20)
        bar    = "#" * filled + "-" * (20 - filled)
        print("  Risk    : " + str(round(proba * 100, 1)) + "%  [" + bar + "]")
    print("  " + "=" * 50)

    separator()
    print("\n  CLINICAL INTERPRETATION:")
    flags = 0
    if patient["Glucose"] > 125:
        print("  [!] Glucose level is HIGH - a key diabetes indicator.")
        flags += 1
    if patient["BMI"] > 30:
        print("  [!] BMI suggests obesity - elevated diabetes risk factor.")
        flags += 1
    if patient["Age"] > 45:
        print("  [!] Age > 45 - increased risk group per ADA guidelines.")
        flags += 1
    if patient["Insulin"] == 0 or patient["Insulin"] < 16:
        print("  [!] Low or zero Insulin - may indicate impaired secretion.")
        flags += 1
    if flags == 0:
        print("  All key indicators appear within normal range.")
    if pred == 1:
        print("\n  Recommendation: Consult a healthcare provider for")
        print("  a fasting glucose test or HbA1c confirmation.")
    else:
        print("\n  No immediate diabetes risk detected by the model.")
        print("  Continue regular checkups and maintain a healthy lifestyle.")
    print()


# ==================================================================
# MODE 2 - Batch CSV Prediction
# ==================================================================

def mode_batch_predict(model):
    print_header("MODE 2 - Batch Predict from CSV File")
    print("\n  The CSV must contain these columns:")
    print("  " + ", ".join(FEATURE_COLS))
    print()

    csv_path = input("  Enter path to your CSV file: ").strip().strip("'\"")
    if not os.path.exists(csv_path):
        print("  File not found: " + csv_path)
        return

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print("  Could not read CSV: " + str(e))
        return

    print("\n  Loaded " + str(len(df)) + " rows x " + str(df.shape[1]) + " columns.")

    try:
        result_df = predict_batch(model, df)
    except ValueError as e:
        print("\n  " + str(e))
        return

    n_diabetic     = int((result_df["Predicted_Outcome"] == 1).sum())
    n_non_diabetic = int((result_df["Predicted_Outcome"] == 0).sum())
    total          = len(result_df)

    separator()
    print("\n  BATCH PREDICTION SUMMARY  (" + str(total) + " patients total)")
    separator()
    print("  Diabetic     : " + str(n_diabetic)     + "  (" + str(round(n_diabetic     / total * 100, 1)) + "%)")
    print("  Non-Diabetic : " + str(n_non_diabetic) + "  (" + str(round(n_non_diabetic / total * 100, 1)) + "%)")
    separator()

    base     = os.path.splitext(csv_path)[0]
    out_path = base + "_predictions.csv"
    result_df.to_csv(out_path, index=False)
    print("\n  Results saved to : " + out_path)
    print("  Columns added    : Predicted_Outcome, Predicted_Label, Diabetic_Probability\n")

    print("  First 5 predictions:")
    separator()
    preview_cols = FEATURE_COLS + ["Predicted_Outcome", "Predicted_Label", "Diabetic_Probability"]
    print(result_df[preview_cols].head(5).to_string(index=False))
    print()


# ==================================================================
# MODE 3 - Model Performance Summary
# ==================================================================

def mode_model_performance(model):
    print_header("MODE 3 - Model Performance Summary")

    dataset_path = input(
        "\n  Enter path to labeled CSV (with Outcome column) [Enter to skip]: "
    ).strip().strip("'\"")

    if not dataset_path:
        print("\n  Skipped. Provide a labeled dataset to see metrics.\n")
        return

    if not os.path.exists(dataset_path):
        print("  File not found: " + dataset_path)
        return

    try:
        df = pd.read_csv(dataset_path)
    except Exception as e:
        print("  Could not read CSV: " + str(e))
        return

    if "Outcome" not in df.columns:
        print("  CSV must contain an 'Outcome' column with values 0 or 1.")
        return

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, confusion_matrix, roc_auc_score
    )

    X = df[FEATURE_COLS]
    y = df["Outcome"].astype(int)

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob) if y_prob is not None else None

    separator()
    print("\n  PERFORMANCE METRICS  (20% held-out test split)")
    separator()
    print("  Accuracy  : " + str(round(acc,  4)) + "   (" + str(round(acc * 100, 2)) + "%)")
    print("  Precision : " + str(round(prec, 4)))
    print("  Recall    : " + str(round(rec,  4)))
    print("  F1-Score  : " + str(round(f1,   4)))
    if auc:
        print("  ROC-AUC   : " + str(round(auc, 4)))

    separator()
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    print("\n  Confusion Matrix:")
    print("                        Predicted 0   Predicted 1")
    print("  Actual 0 (Non-Diab)   " + str(cm[0][0]).rjust(8) + "      " + str(cm[0][1]).rjust(8))
    print("  Actual 1 (Diabetic)   " + str(cm[1][0]).rjust(8) + "      " + str(cm[1][1]).rjust(8))
    print("\n  True Positives  (TP) : " + str(tp) + "  - Correctly caught Diabetics")
    print("  False Negatives (FN) : " + str(fn) + "  - Missed Diabetics  [!]")
    print("  True Negatives  (TN) : " + str(tn) + "  - Correctly cleared Non-Diabetics")
    print("  False Positives (FP) : " + str(fp) + "  - False alarms")
    print("  Specificity          : " + str(round(specificity, 4)))
    separator()
    print()


# ==================================================================
# MAIN MENU
# ==================================================================

def main():
    print(BANNER)

    print("  Loading model from : " + MODEL_PATH)
    print("  Please wait...", end=" ", flush=True)
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!\n")

    try:
        clf_name = type(model.named_steps["clf"]).__name__
    except Exception:
        clf_name = type(model).__name__

    print("  Classifier in use : " + clf_name)
    if hasattr(model, "named_steps"):
        print("  Pipeline steps    : " + str(list(model.named_steps.keys())))
    print()

    while True:
        separator("=")
        print("\n  MAIN MENU")
        separator()
        print("  [1]  Single patient prediction  (manual input)")
        print("  [2]  Batch prediction from CSV  (bulk records)")
        print("  [3]  Model performance summary  (accuracy / F1 / AUC)")
        print("  [4]  Exit")
        separator()
        choice = input("  Select option [1-4]: ").strip()

        if choice == "1":
            mode_single_predict(model)
        elif choice == "2":
            mode_batch_predict(model)
        elif choice == "3":
            mode_model_performance(model)
        elif choice == "4":
            print("\n  Thank you for using the Diabetes Risk Prediction System!\n")
            sys.exit(0)
        else:
            print("  Invalid option. Please enter 1, 2, 3, or 4.\n")
            continue

        input("\n  Press [Enter] to return to main menu...")


if __name__ == "__main__":
    main()