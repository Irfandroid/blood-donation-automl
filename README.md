# Blood donation AutoML

A donor-return classifier with a small, explicit pipeline search and a one-page web app.

![App](docs/app.png)

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py          # http://127.0.0.1:8791
pytest -q
```

## What it does

- Searches five pipelines: logistic regression, random forest, and histogram gradient boosting, with standard and min-max scaling.
- Ranks them with four-fold stratified cross-validation.
- Refits the winner and evaluates once on a holdout split.
- Chooses the lowest threshold that still reaches 70% recall, because a missed repeat donor costs more than a reminder.
- Shows the probability, the decision, and the top three feature contributions in the app.

## Result

| Metric | Value |
|---|---|
| Holdout ROC AUC | 0.786 |
| Recall | 0.704 at threshold 0.63 |
| Chosen pipeline | Logistic regression, standard scaler |
| Data | 1,200 synthetic rows, fixed seed |

The CSV is synthetic and labeled. Replace `data/blood_donations.csv` with the real Give Life data and retrain.

MIT licensed.
