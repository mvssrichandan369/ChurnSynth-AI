"""Statistical-fidelity and analytics helpers.

Without real data we validate *face validity*: do relationships have the direction a
domain expert expects?  Where a reference table exists (e.g. Telco, or a second seed)
`compare_distributions` gives KS / Jensen-Shannon distances.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from src.generator.features import ID_COLS, LABEL

# feature -> expected sign of correlation with churn
EXPECTED_SIGNS = {
    "late_rate_win": +1, "skip_rate_win": +1, "failed_payments_win": +1,
    "neg_tickets_win": +1, "avg_resolution_hours_win": +1,
    "logins_win": -1, "app_minutes_mean": -1, "customization_changes_win": -1,
    "avg_sentiment_win": -1,
}


def feature_columns(flat: pd.DataFrame) -> list[str]:
    return [c for c in flat.columns if c not in ID_COLS + [LABEL]]


def numeric_summary(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    cols = cols or df.select_dtypes("number").columns.tolist()
    return df[cols].describe(percentiles=[.05, .5, .95]).T.round(3)


def churn_by_group(flat: pd.DataFrame, col: str, bins: int | None = None) -> pd.DataFrame:
    g = flat[col]
    if bins and pd.api.types.is_numeric_dtype(g):
        g = pd.qcut(g, bins, duplicates="drop").astype(str)
    out = flat.assign(_g=g).groupby("_g")[LABEL].agg(["mean", "count"]).reset_index()
    return out.rename(columns={"_g": col, "mean": "churn_rate", "count": "n"})


def correlation_with_label(flat: pd.DataFrame) -> pd.Series:
    num = flat[feature_columns(flat)].select_dtypes("number")
    return num.corrwith(flat[LABEL]).sort_values()


def directional_checks(flat: pd.DataFrame) -> pd.DataFrame:
    corr = correlation_with_label(flat)
    rows = []
    for f, sign in EXPECTED_SIGNS.items():
        if f in corr.index and not np.isnan(corr[f]):
            rows.append({"feature": f, "expected": "+" if sign > 0 else "-",
                         "corr_with_churn": round(float(corr[f]), 3),
                         "passed": bool(np.sign(corr[f]) == sign)})
    return pd.DataFrame(rows)


def _durations(subs: pd.DataFrame, last_month: str):
    s1 = subs[subs["spell"] == 1]
    start = s1["start_date"].dt.to_period("M")
    last = pd.Period(last_month, "M")
    event = s1["end_date"].notna().to_numpy()
    end = s1["end_date"].dt.to_period("M")
    dur = np.where(event, (end - start).apply(lambda x: x.n if pd.notna(x) else 0) + 1,
                   (last - start).apply(lambda x: x.n) + 1)
    return s1, start, dur.astype(int), event


def survival_curve(subs: pd.DataFrame, last_month: str) -> pd.DataFrame:
    """Kaplan-Meier retention curve over tenure months (first subscription spell)."""
    _, _, dur, event = _durations(subs, last_month)
    tmax = int(dur.max())
    d = np.bincount(dur[event], minlength=tmax + 2)[: tmax + 1]
    all_ = np.bincount(dur, minlength=tmax + 2)[: tmax + 1]
    at_risk = all_[::-1].cumsum()[::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        surv = np.cumprod(1 - np.where(at_risk > 0, d / np.maximum(at_risk, 1), 0))
    return pd.DataFrame({"tenure_month": np.arange(tmax + 1), "survival": surv})[1:]


def cohort_retention(subs: pd.DataFrame, last_month: str, max_k: int = 12) -> pd.DataFrame:
    """Rows = signup cohort, cols = months since signup, value = share still subscribed."""
    s1, start, dur, event = _durations(subs, last_month)
    last = pd.Period(last_month, "M")
    cohorts = sorted(start.unique())
    out = pd.DataFrame(index=[str(c) for c in cohorts], columns=range(max_k + 1), dtype=float)
    for c in cohorts:
        mask = (start == c).to_numpy()
        observable = (last - c).n
        for k in range(min(max_k, observable) + 1):
            still = ~(event[mask] & (dur[mask] <= k))
            out.loc[str(c), k] = still.mean()
    return out


def monthly_churn_events(subs: pd.DataFrame) -> pd.DataFrame:
    ev = subs[subs["end_date"].notna()].copy()
    ev["month"] = ev["end_date"].dt.to_period("M").dt.to_timestamp()
    return ev.groupby("month").size().rename("churn_events").reset_index()


def compare_distributions(a: pd.DataFrame, b: pd.DataFrame, num_cols=(), cat_cols=()) -> pd.DataFrame:
    rows = []
    for c in num_cols:
        if c in a and c in b:
            ks = stats.ks_2samp(a[c].dropna(), b[c].dropna())
            rows.append({"column": c, "type": "numeric", "metric": "KS", "value": round(float(ks.statistic), 4)})
    for c in cat_cols:
        if c in a and c in b:
            p = a[c].value_counts(normalize=True); q = b[c].value_counts(normalize=True)
            idx = p.index.union(q.index)
            js = jensenshannon(p.reindex(idx, fill_value=0), q.reindex(idx, fill_value=0))
            rows.append({"column": c, "type": "categorical", "metric": "JS", "value": round(float(js), 4)})
    return pd.DataFrame(rows)
