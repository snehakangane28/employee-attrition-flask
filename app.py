import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from train_model import CATEGORICAL, NUMERIC

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "attrition_model.joblib"
METRICS_PATH = BASE / "model" / "metrics.json"

app = Flask(__name__)

if not MODEL_PATH.exists():
    raise SystemExit("Model not found. Run `python train_model.py` first.")

model = joblib.load(MODEL_PATH)
metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}

FIELDS = [
    # name, label, min, max, default
    ("Age", "Age", 18, 65, 32),
    ("MonthlyIncome", "Monthly income (USD)", 1000, 25000, 5500),
    ("DistanceFromHome", "Distance from home (km)", 1, 50, 10),
    ("TotalWorkingYears", "Total working years", 0, 45, 8),
    ("YearsAtCompany", "Years at this company", 0, 40, 4),
    ("YearsSinceLastPromotion", "Years since last promotion", 0, 15, 2),
    ("NumCompaniesWorked", "Companies worked at before", 0, 10, 2),
]
RATINGS = [
    ("JobSatisfaction", "Job satisfaction"),
    ("EnvironmentSatisfaction", "Work environment satisfaction"),
    ("WorkLifeBalance", "Work-life balance"),
]


def risk_level(p):
    if p >= 0.6:
        return "High"
    if p >= 0.3:
        return "Medium"
    return "Low"


def predict(data):
    row = {c: float(data[c]) for c in NUMERIC}
    for c in CATEGORICAL:
        row[c] = data[c]
    p = float(model.predict_proba(pd.DataFrame([row]))[0][1])
    return {"probability": round(p, 4), "risk": risk_level(p)}


@app.route("/", methods=["GET", "POST"])
def index():
    values = {f[0]: f[4] for f in FIELDS}
    values.update({r[0]: 3 for r in RATINGS})
    values["OverTime"] = "No"
    result, error = None, None

    if request.method == "POST":
        values.update(request.form.to_dict())
        try:
            result = predict(values)
        except (KeyError, ValueError):
            error = "Please fill in every field with a valid number."

    return render_template(
        "index.html", fields=FIELDS, ratings=RATINGS, values=values,
        result=result, error=error, metrics=metrics,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    missing = [c for c in NUMERIC + CATEGORICAL if c not in data]
    if missing:
        return jsonify({"error": "Missing fields", "fields": missing}), 400
    try:
        return jsonify(predict(data))
    except ValueError:
        return jsonify({"error": "Numeric fields must be numbers"}), 400


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True)
