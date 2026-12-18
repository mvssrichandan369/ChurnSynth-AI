"""Tests for evaluation: leakage detector, range/duplicate/integrity checks, models, fidelity."""
from functools import lru_cache

import numpy as np

from src.config import preset
from src.evaluation import fidelity, model_eval, quality_checks
from src.generator.pipeline import generate_dataset


@lru_cache(maxsize=None)
def ds():
    return generate_dataset(preset("baseline", n_customers=2500, seed=21))


def test_clean_data_has_no_leakage_suspects():
    leak = quality_checks.check_leakage(ds().flat)
    assert not leak["suspicious"].any(), leak[leak.suspicious]
    assert leak["univariate_auc"].max() < 0.85


def test_injected_leak_is_detected():
    flat = ds().flat.copy()
    rng = np.random.default_rng(0)
    flat["future_signal"] = flat["churned"] + rng.normal(0, 0.05, len(flat))
    leak = quality_checks.check_leakage(flat)
    assert "future_signal" in leak.loc[leak.suspicious, "feature"].tolist()


def test_suspicious_column_name_flagged():
    flat = ds().flat.copy()
    flat["churn_date_estimate"] = 1
    leak = quality_checks.check_leakage(flat)
    assert "churn_date_estimate" in leak.loc[leak.suspicious, "feature"].tolist()


def test_range_check_catches_impossible_values():
    flat = ds().flat.copy()
    flat.loc[0, "age"] = 3
    flat.loc[1, "skip_rate_win"] = 1.7
    issues = quality_checks.check_ranges(flat)
    assert any("age" in i for i in issues) and any("skip_rate_win" in i for i in issues)


def test_duplicate_check_counts_duplicates():
    flat = ds().flat
    import pandas as pd
    dup = pd.concat([flat, flat.iloc[:5]], ignore_index=True)
    assert quality_checks.check_duplicates(dup, key="customer_id")["exact_duplicate_rows"] == 5


def test_referential_integrity_clean_and_broken():
    tables = {k: v.copy() for k, v in ds().tables.items()}
    assert quality_checks.check_referential_integrity(tables) == []
    tables["payments"].loc[0, "customer_id"] = "C999999"
    assert any("unknown customer_id" in i for i in quality_checks.check_referential_integrity(tables))


def test_directional_checks_mostly_pass():
    chk = fidelity.directional_checks(ds().flat)
    assert chk["passed"].mean() >= 0.8


def test_survival_curve_is_monotone_and_bounded():
    d = ds()
    s = fidelity.survival_curve(d.tables["subscriptions"], d.meta["last_month"])["survival"].to_numpy()
    assert (np.diff(s) <= 1e-12).all() and 0 < s.min() <= s.max() <= 1


def test_cohort_retention_starts_at_one():
    d = ds()
    r = fidelity.cohort_retention(d.tables["subscriptions"], d.meta["last_month"], 6)
    assert (r[0] == 1.0).all()


def test_models_train_and_beat_chance():
    res = model_eval.train_and_evaluate(ds().flat, models=("logreg", "rf", "xgb"))
    m = res["metrics"]
    assert len(m) == 3
    assert (m[["accuracy", "precision", "recall", "f1", "roc_auc"]].to_numpy() >= 0).all()
    assert (m["roc_auc"] > 0.6).all()


def test_time_split_runs():
    res = model_eval.train_and_evaluate(ds().flat, models=("logreg",), split="time")
    assert res["n_test"] > 0 and res["metrics"]["roc_auc"].iloc[0] > 0.55


def test_compare_distributions_identical_is_zero():
    flat = ds().flat
    out = fidelity.compare_distributions(flat, flat, ["age"], ["plan_type"])
    assert (out["value"] == 0).all()


def test_telco_compare_runs_on_telco_shaped_csv():
    import tempfile, pathlib
    import pandas as pd
    from src.evaluation import telco_compare
    rng = np.random.default_rng(0)
    n = 800
    tenure = rng.integers(1, 72, n)
    tel = pd.DataFrame({"tenure": tenure, "MonthlyCharges": rng.normal(65, 25, n).clip(18, 120),
                        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
                        "Churn": rng.choice(["Yes", "No"], n, p=[0.27, 0.73])})
    p = pathlib.Path(tempfile.mkdtemp()) / "telco.csv"
    tel.to_csv(p, index=False)
    loaded = telco_compare.load_telco(p)
    rep = telco_compare.compare_to_telco(ds().flat, loaded)
    assert 0 <= rep["tstr_auc_on_telco"] <= 1 and "ks_tenure_months" in rep
    assert telco_compare.load_telco("does_not_exist.csv") is None
