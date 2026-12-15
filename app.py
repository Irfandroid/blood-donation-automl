"""Blood donation AutoML with a one-page web app.

Run: python app.py  ->  http://127.0.0.1:8791
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import automl  # noqa: E402
import ui  # noqa: E402

app = FastAPI(title="Blood donation AutoML")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
REPO = "https://github.com/Irfandroid/blood-donation-automl"


@lru_cache(maxsize=1)
def trained():
    frame = pd.read_csv(ROOT / "data" / "blood_donations.csv")
    return automl.search(frame)


def report() -> dict:
    return json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))


def form(values: dict) -> str:
    return f"""
    <form class="form" method="post" action="/predict">
      <div class="row">
        {ui.field("Months since last donation", "recency_months", values["recency_months"], min="0", max="30")}
        {ui.field("Total donations", "frequency", values["frequency"], min="0", max="50")}
      </div>
      <div class="row">
        {ui.field("Total volume (cc)", "monetary_cc", values["monetary_cc"], min="0", max="20000", step="50")}
        {ui.field("Months since first donation", "time_months", values["time_months"], min="0", max="120")}
      </div>
      {ui.submit("Score donor")}
    </form>"""


def page(result: str = "", values: dict | None = None) -> str:
    values = values or {"recency_months": 6, "frequency": 4,
                        "monetary_cc": 1250, "time_months": 30}
    metrics = report()
    return ui.layout(
        number="01", level="Beginner",
        title="Blood donation AutoML",
        summary="Predict whether a donor returns. Five candidate pipelines are ranked by cross-validation, then one holdout decides the threshold.",
        stack=["scikit-learn", "AutoML", "classification"],
        body=form(values),
        result=result,
        evidence=[("Search space", f"{metrics['search_space']} pipelines"),
                  ("Best CV AUC", f"{metrics['trials'][0]['cv_auc_mean']:.3f}"),
                  ("Holdout AUC", f"{metrics['holdout']['roc_auc']:.3f}"),
                  ("Recall", f"{metrics['holdout']['recall']:.3f} at {metrics['holdout']['threshold']:.2f}")],
        note="The first score trains the search once (about ten seconds), then it is cached. The threshold is tuned for recall, not fixed at 0.5.",
        repo=REPO,
    )


@app.get("/", response_class=HTMLResponse)
def index():
    return page()


@app.post("/predict", response_class=HTMLResponse)
def predict(recency_months: int = Form(6), frequency: int = Form(4),
            monetary_cc: float = Form(1250), time_months: int = Form(30)):
    values = {"recency_months": recency_months, "frequency": frequency,
              "monetary_cc": monetary_cc, "time_months": time_months}
    try:
        bundle = trained()
        row = pd.DataFrame([values])[automl.FEATURES]
        probability = float(bundle["model"].predict_proba(row)[0, 1])
        threshold = bundle["threshold"]
        pipeline = bundle["model"]
        scaled = pipeline.named_steps["scale"].transform(row)[0]
        weights = pipeline.named_steps["model"].coef_[0]
        factors = sorted(
            ({"feature": name.replace("_", " "), "impact": round(float(w * v), 2)}
             for name, w, v in zip(automl.FEATURES, weights, scaled)),
            key=lambda item: abs(item["impact"]), reverse=True)
        factor_html = "".join(
            f'<li><span>{ui.esc(f["feature"])}</span><b class="{"pos" if f["impact"] >= 0 else "neg"}">'
            f'{f["impact"]:+.2f}</b></li>' for f in factors[:3])
        result = f"""
          <div class="big">{probability:.1%} <small>probability</small></div>
          <p style="margin:8px 0 0">{ui.badge("likely to donate" if probability >= threshold else "below threshold",
                                              "ok" if probability >= threshold else "bad")}</p>
          <div class="meter {"leaf" if probability >= threshold else ""}"><i style="width:{probability*100:.0f}%"></i></div>
          <p class="small" style="margin-top:6px">Decision threshold {threshold:.2f} · holdout AUC {bundle["metrics"]["holdout"]["roc_auc"]:.3f}</p>
          <ul class="factors">{factor_html}</ul>"""
    except Exception as exc:
        result = f'<p class="note warn" role="alert">Could not score this row: {ui.esc(exc)}</p>'
    return page(result, values)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8791, log_level="warning")
