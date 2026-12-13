"""Train the attrition model and save it to model/attrition_model.joblib.

Uses the IBM HR Analytics dataset if you place it at
data/HR-Employee-Attrition.csv (download from Kaggle).
Otherwise a synthetic dataset with similar columns is generated so the
project runs out of the box.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).parent
CSV = BASE / "data" / "HR-Employee-Attrition.csv"
MODEL_PATH = BASE / "model" / "attrition_model.joblib"
METRICS_PATH = BASE / "model" / "metrics.json"

NUMERIC = [
    "Age", "MonthlyIncome", "DistanceFromHome", "JobSatisfaction",
    "WorkLifeBalance", "EnvironmentSatisfaction", "YearsAtCompany",
    "TotalWorkingYears", "NumCompaniesWorked", "YearsSinceLastPromotion",
]
CATEGORICAL = ["OverTime"]
TARGET = "Attrition"


def synthetic_data(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Age": rng.integers(18, 60, n),
        "MonthlyIncome": rng.integers(1500, 20000, n),
        "DistanceFromHome": rng.integers(1, 30, n),
        "JobSatisfaction": rng.integers(1, 5, n),
        "WorkLifeBalance": rng.integers(1, 5, n),
        "EnvironmentSatisfaction": rng.integers(1, 5, n),
        "YearsAtCompany": rng.integers(0, 25, n),
        "NumCompaniesWorked": rng.integers(0, 9, n),
        "YearsSinceLastPromotion": rng.integers(0, 12, n),
        "OverTime": rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
    })
    df["TotalWorkingYears"] = (df["YearsAtCompany"] + rng.integers(0, 15, n)).clip(upper=40)
    z = (
        -1.2
        + 1.3 * (df["OverTime"] == "Yes")
        - 0.45 * (df["JobSatisfaction"] - 2.5)
        - 0.35 * (df["WorkLifeBalance"] - 2.5)
        - 0.25 * (df["EnvironmentSatisfaction"] - 2.5)
        - 0.00012 * (df["MonthlyIncome"] - 6500)
        + 0.04 * (df["DistanceFromHome"] - 9)
        - 0.05 * (df["Age"] - 37)
        + 0.15 * df["NumCompaniesWorked"]
        + 0.08 * df["YearsSinceLastPromotion"]
    )
    p = 1 / (1 + np.exp(-z))
    df[TARGET] = np.where(rng.random(n) < p, "Yes", "No")
    return df


def load_data():
    if CSV.exists():
        print(f"Using real dataset: {CSV}")
        return pd.read_csv(CSV)
    print("Real dataset not found, generating synthetic data.")
    return synthetic_data()


def main():
    df = load_data()
    X = df[NUMERIC + CATEGORICAL]
    y = (df[TARGET] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    pipe = Pipeline([
        ("pre", pre),
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1)),
    ])
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "roc_auc": round(roc_auc_score(y_test, proba), 3),
        "rows": int(len(df)),
        "attrition_rate": round(float(y.mean()), 3),
    }
    print(classification_report(y_test, pred))
    print(metrics)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
