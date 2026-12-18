"""Tests for config, generator, simulator behaviour and reproducibility."""
from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import ScenarioConfig, preset
from src.generator.pipeline import generate_dataset


@lru_cache(maxsize=None)
def ds(scenario="baseline", n=2500, seed=7, rate=0.15):
    return generate_dataset(preset(scenario, n_customers=n, seed=seed, base_churn_rate=rate))


def test_config_clamps_bad_values():
    cfg = ScenarioConfig(n_customers=5, base_churn_rate=5, scenario_type="nonsense", price_hike_pct=-3)
    assert cfg.n_customers == 200 and cfg.base_churn_rate == 0.6
    assert cfg.scenario_type == "baseline" and cfg.price_hike_pct == 0.0
    assert cfg.adjustments


def test_personas_normalised():
    cfg = ScenarioConfig(personas=[{"name": "a", "share": 2, "price_sens_shift": 9}, {"name": "b", "share": 2}])
    assert abs(sum(p["share"] for p in cfg.personas) - 1) < 1e-9
    assert max(p["price_sens_shift"] for p in cfg.personas) <= 0.3


def test_reproducible_same_seed():
    a = generate_dataset(preset("baseline", n_customers=600, seed=3))
    b = generate_dataset(preset("baseline", n_customers=600, seed=3))
    pd.testing.assert_frame_equal(a.flat, b.flat)
    pd.testing.assert_frame_equal(a.tables["payments"], b.tables["payments"])


def test_different_seed_differs():
    a = generate_dataset(preset("baseline", n_customers=600, seed=3))
    b = generate_dataset(preset("baseline", n_customers=600, seed=4))
    assert not a.tables["customers"]["age"].equals(b.tables["customers"]["age"])


def test_churn_rate_matches_target():
    for target in (0.08, 0.15, 0.30):
        d = ds(rate=target)
        assert abs(d.flat["churned"].mean() - target) < 0.04, (target, d.flat["churned"].mean())


def test_all_tables_present_and_keys_unique():
    d = ds()
    for t in ("customers", "subscriptions", "monthly_activity", "support_tickets", "payments", "ml_flat"):
        assert len(d.tables[t]) > 0
    assert d.tables["customers"]["customer_id"].is_unique
    assert d.tables["support_tickets"]["ticket_id"].is_unique
    assert d.tables["payments"]["payment_id"].is_unique


def test_no_negative_counts():
    d = ds()
    m = d.tables["monthly_activity"]
    for c in ("units_delivered", "skips", "late_events", "logins", "app_usage_minutes", "customization_changes"):
        assert (m[c] >= 0).all()
    assert (m["late_events"] <= m["units_delivered"]).all()


def test_status_values_and_reasons():
    s = ds().tables["subscriptions"]
    assert set(s["status"]) <= {"active", "paused", "churned"}
    assert s.loc[s.status == "churned", "churn_reason"].notna().all()
    assert (s.loc[s.status != "churned", "end_date"].isna()).all()


def test_label_horizon_is_respected():
    """label=1 rows must churn 1..H months after their cutoff; label=0 rows must not."""
    d = ds()
    H = d.cfg.label_horizon
    first = d.tables["subscriptions"].query("spell == 1").set_index("customer_id")
    f = d.flat.join(first[["end_date"]], on="customer_id")
    gap = (f["end_date"].dt.to_period("M") - f["cutoff_month"].dt.to_period("M")).apply(lambda x: x.n if pd.notna(x) else np.nan)
    pos = f["churned"] == 1
    assert gap[pos].between(1, H).all()
    assert not gap[~pos].between(1, H).any()


def test_features_only_use_pre_cutoff_data():
    d = ds()
    assert (d.flat["tenure_months"] >= d.cfg.obs_window).all()
    cust = d.tables["customers"].set_index("customer_id")["signup_date"]
    signup_p = d.flat["customer_id"].map(cust).dt.to_period("M")
    months_since = (d.flat["cutoff_month"].dt.to_period("M") - signup_p).apply(lambda x: x.n) + 1
    assert (months_since == d.flat["tenure_months"]).all()


def test_annual_customers_only_churn_at_renewal_or_payment_failure():
    d = ds()
    s = d.tables["subscriptions"].query("spell == 1 and status == 'churned'")
    plan = d.tables["customers"].set_index("customer_id")["plan_type"]
    s = s[s["customer_id"].map(plan) == "annual"]
    s = s[s["churn_reason"] != "payment_failure"]
    months = (s["end_date"].dt.to_period("M") - s["start_date"].dt.to_period("M")).apply(lambda x: x.n) + 1
    assert (months % 12 == 0).all()


def test_price_hike_raises_churn_over_baseline():
    base = generate_dataset(preset("baseline", n_customers=2500, seed=11)).flat["churned"].mean()
    hike = generate_dataset(preset("price_hike", n_customers=2500, seed=11, price_hike_pct=30)).flat["churned"].mean()
    assert hike > base + 0.01


def test_supply_disruption_raises_late_deliveries_in_window():
    d = generate_dataset(preset("supply_chain_disruption", n_customers=2000, seed=5, disruption_start=8,
                                disruption_length=3, disruption_severity=0.9))
    m = d.tables["monthly_activity"]
    rate = m.groupby("month_index").apply(lambda g: g["late_events"].sum() / max(g["units_delivered"].sum(), 1))
    assert rate.loc[8:10].mean() > 2 * rate.loc[2:6].mean()


def test_promo_heavy_has_more_discounted_customers():
    p = generate_dataset(preset("promo_heavy", n_customers=1500, seed=2, promo_share=0.8))
    b = generate_dataset(preset("baseline", n_customers=1500, seed=2))
    assert p.tables["customers"]["discount_used"].mean() > b.tables["customers"]["discount_used"].mean() + 0.3


def test_text_matches_sentiment_in_fallback():
    t = ds().tables["support_tickets"]
    assert t["message"].str.len().min() > 5
    assert set(t["sentiment"]) <= {"negative", "neutral", "positive"}
    # negative tickets should have lower scores than positive ones
    assert t.loc[t.sentiment == "negative", "sentiment_score"].max() < t.loc[t.sentiment == "positive", "sentiment_score"].min()
