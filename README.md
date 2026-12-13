# Employee Attrition Prediction (Flask)

A Flask web app that predicts how likely an employee is to leave, using a
scikit-learn Random Forest model.

## Project structure
```
employee-attrition-flask/
├── app.py              # Flask app (web form + JSON API)
├── train_model.py      # Trains and saves the model
├── requirements.txt
├── data/               # Put HR-Employee-Attrition.csv here (optional)
├── model/              # Saved model + metrics (created by training)
├── templates/index.html
└── static/style.css
```

## Run locally
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train_model.py           # creates model/attrition_model.joblib
python app.py                   # open http://127.0.0.1:5000
```

## Use the real dataset (recommended)
Download the IBM HR Analytics Employee Attrition dataset from Kaggle, save it as
`data/HR-Employee-Attrition.csv`, then run `python train_model.py` again.
Without it, the script trains on synthetic data so the app still works.

## API
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Age":29,"MonthlyIncome":3200,"DistanceFromHome":18,"JobSatisfaction":1,
       "WorkLifeBalance":2,"EnvironmentSatisfaction":2,"YearsAtCompany":1,
       "TotalWorkingYears":4,"NumCompaniesWorked":3,"YearsSinceLastPromotion":1,
       "OverTime":"Yes"}'
```

## Production
```bash
gunicorn app:app
```
