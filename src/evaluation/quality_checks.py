"""Data-quality validators: leakage, unrealistic values, duplicates, referential integrity."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.generator.features import ID_COLS, LABEL

SUSPICIOUS_NAMES = ("churn", "cancel", "end_date", "status", "reason", "label", "target")

RANGE_RULES = {  # column: (min, max)
    "age": (18, 90), "price": (1, 100000), "tenure_months": (1, 60),
    "skip_rate_win": (0, 1), "late_rate_win": (0, 1), "avg_sentiment_win": (-1, 1),
    "logins_win": (0, 1000), "app_minutes_mean": (0, 2000),
}


def check_leakage(flat: pd.DataFrame, label: str = LABEL, auc_threshold: float = 0.95,
                  corr_threshold: float = 0.90) -> pd.DataFrame:
    """Flag features that predict the label 'too well' alone, or have suspicious names."""
    y = flat[label].to_numpy()
    rows = []
    for c in flat.columns:
        if c in ID_COLS or c == label:
            continue
        s = flat[c]
        if pd.api.types.is_numeric_dtype(s):
            x = s.fillna(s.median()).to_numpy(float)
            auc = roc_auc_score(y, x) if np.ptp(x) > 0 and len(set(y)) > 1 else 0.5
            corr = abs(np.corrcoef(x, y)[0, 1]) if np.ptp(x) > 0 else 0.0
        else:  # target-mean encode (in-sample => optimistic, fine for a smoke test)
            enc = flat.groupby(c)[label].transform("mean")
            auc = roc_auc_score(y, enc) if len(set(y)) > 1 else 0.5
            corr = abs(np.corrcoef(enc, y)[0, 1]) if enc.nunique() > 1 else 0.0
        auc = max(auc, 1 - auc)
        name_flag = any(t in c.lower() for t in SUSPICIOUS_NAMES)
        rows.append({"feature": c, "univariate_auc": round(float(auc), 4), "abs_corr": round(float(corr), 4),
                     "name_flag": name_flag,
                     "suspicious": bool(auc > auc_threshold or corr > corr_threshold or name_flag)})
    return pd.DataFrame(rows).sort_values("univariate_auc", ascending=False).reset_index(drop=True)


def check_ranges(df: pd.DataFrame, rules: dict | None = None) -> list[str]:
    issues = []
    for col, (lo, hi) in (rules or RANGE_RULES).items():
        if col in df:
            bad = int(((df[col] < lo) | (df[col] > hi)).sum())
            if bad:
                issues.append(f"{col}: {bad} values outside [{lo}, {hi}]")
    num = df.select_dtypes("number")
    neg_ok = {"sentiment_score", "avg_sentiment_win", "logins_trend", "app_minutes_trend"}
    for col in num.columns:
        if col not in neg_ok and (num[col] < 0).any() and col not in RANGE_RULES:
            issues.append(f"{col}: {(num[col] < 0).sum()} negative values")
    if df.isna().any().any():
        na = df.isna().sum(); issues += [f"{c}: {v} missing" for c, v in na[na > 0].items()
                                         if c not in ("end_date", "churn_reason")]
    return issues


def check_duplicates(df: pd.DataFrame, key: str | None = None, feature_cols=None) -> dict:
    out = {"exact_duplicate_rows": int(df.duplicated().sum())}
    if key:
        out["duplicate_keys"] = int(df[key].duplicated().sum())
    cols = feature_cols or df.select_dtypes("number").columns.difference(["churned"]).tolist()
    if cols:
        sig = df[cols].round(2).astype(str).agg("|".join, axis=1)
        out["near_duplicate_feature_rows"] = int(sig.duplicated().sum())
    return out


def check_referential_integrity(tables: dict) -> list[str]:
    """Foreign keys, date logic and one-to-many consistency across the relational tables."""
    issues = []
    cust = set(tables["customers"]["customer_id"])
    subs = tables["subscriptions"]
    for name in ("subscriptions", "monthly_activity", "support_tickets", "payments"):
        orphans = (~tables[name]["customer_id"].isin(cust)).sum()
        if orphans:
            issues.append(f"{name}: {orphans} rows with unknown customer_id")
    for name in ("support_tickets", "payments"):
        orphans = (~tables[name]["subscription_id"].isin(set(subs["subscription_id"]))).sum()
        if orphans:
            issues.append(f"{name}: {orphans} rows with unknown subscription_id")
    if (subs["end_date"].notna() & (subs["end_date"] < subs["start_date"])).any():
        issues.append("subscriptions: end_date before start_date")
    if subs["subscription_id"].duplicated().any():
        issues.append("subscriptions: duplicate subscription_id")
    signup = tables["customers"].set_index("customer_id")["signup_date"]
    tk = tables["support_tickets"]
    if len(tk) and (tk["created_date"] < tk["customer_id"].map(signup)).any():
        issues.append("support_tickets: ticket before signup")
    pay = tables["payments"]
    ch = pay[pay["payment_type"] == "charge"]
    if (ch["payment_date"] < ch["customer_id"].map(signup)).any():
        issues.append("payments: charge before signup")
    churned_no_reason = ((subs["status"] == "churned") & subs["churn_reason"].isna()).sum()
    if churned_no_reason:
        issues.append(f"subscriptions: {churned_no_reason} churned rows without reason")
    return issues


def run_all(tables: dict) -> dict:
    flat = tables["ml_flat"]
    leak = check_leakage(flat)
    return {
        "leakage_suspects": leak[leak["suspicious"]]["feature"].tolist(),
        "max_univariate_auc": float(leak["univariate_auc"].max()),
        "range_issues": check_ranges(flat) + check_ranges(tables["customers"]),
        "duplicates_flat": check_duplicates(flat, key="customer_id"),
        "duplicates_tickets": {"exact_duplicate_messages_pct": round(float(
            tables["support_tickets"]["message"].duplicated().mean() * 100), 1)},
        "integrity_issues": check_referential_integrity(tables),
    }
