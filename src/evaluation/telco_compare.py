"""Optional comparison with the public IBM Telco churn CSV (data/telco.csv).

We only compare *concepts that exist in both worlds*: tenure, monthly charge, contract
type (monthly/annual) and overall churn rate.  Telco is telecom, not subscription boxes,
so this is a plausibility benchmark, not a ground-truth validation (see limitations).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def load_telco(path: str | Path = "data/telco.csv") -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    return parse_telco(pd.read_csv(p))


def parse_telco(df: pd.DataFrame) -> pd.DataFrame | None:
    """Normalise a raw IBM-Telco DataFrame (e.g. an in-memory upload). None if columns missing."""
    need = {"tenure", "MonthlyCharges", "Contract", "Churn"}
    if not need.issubset(df.columns):
        return None
    return pd.DataFrame({
        "tenure_months": pd.to_numeric(df["tenure"], errors="coerce"),
        "monthly_price": pd.to_numeric(df["MonthlyCharges"], errors="coerce"),
        "annual_contract": (df["Contract"] != "Month-to-month").astype(int),
        "churned": (df["Churn"].astype(str).str.lower() == "yes").astype(int)}).dropna()


def _synth_view(flat: pd.DataFrame) -> pd.DataFrame:
    term = flat["plan_type"].map({"monthly": 1, "quarterly": 3, "annual": 12})
    return pd.DataFrame({"tenure_months": flat["tenure_months"], "monthly_price": flat["price"] / term,
                         "annual_contract": (flat["plan_type"] != "monthly").astype(int),
                         "churned": flat["churned"]})


def compare_to_telco(flat: pd.DataFrame, telco: pd.DataFrame) -> dict:
    s = _synth_view(flat)
    feats = ["tenure_months", "monthly_price", "annual_contract"]
    report = {"churn_rate": {"synthetic": round(float(s.churned.mean()), 3), "telco": round(float(telco.churned.mean()), 3)}}
    for f in feats[:2]:
        ks = stats.ks_2samp(s[f], telco[f])
        report[f"ks_{f}"] = round(float(ks.statistic), 3)
    report["churn_by_contract"] = {
        "synthetic": s.groupby("annual_contract").churned.mean().round(3).to_dict(),
        "telco": telco.groupby("annual_contract").churned.mean().round(3).to_dict()}
    # Train-on-Synthetic, Test-on-Real: does structure learned here transfer at all?
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(s[feats], s.churned)
    report["tstr_auc_on_telco"] = round(float(roc_auc_score(telco.churned, model.predict_proba(telco[feats])[:, 1])), 3)
    return report
