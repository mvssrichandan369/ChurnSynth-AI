"""Tests for the digital scenarios, product families, markets and the scenario parser."""
import re

import pytest

from src.config import SCENARIO_TYPES, ScenarioConfig, preset, product_family
from src.generator.pipeline import generate_dataset
from src.llm.scenario_parser import parse_scenario


def _rate(scenario, **kw):
    kw.setdefault("n_customers", 3000)
    kw.setdefault("seed", 42)
    return generate_dataset(preset(scenario, **kw)).flat["churned"].mean()


# ---- the four digital scenarios must actually change churn -------------------------------
def test_competitor_launch_raises_churn():
    assert _rate("competitor_launch") > _rate("baseline") + 0.02


def test_feature_removal_raises_churn():
    assert _rate("feature_removal", promo_share=0.6) > _rate("baseline") + 0.01


def test_free_trial_raises_churn():
    assert _rate("free_trial_conversion") > _rate("baseline") + 0.02


def test_content_refresh_lowers_churn():
    assert _rate("content_library_refresh") < _rate("baseline") - 0.01


@pytest.mark.parametrize("scenario", ["competitor_launch", "feature_removal", "content_library_refresh"])
def test_severity_zero_equals_baseline(scenario):
    assert abs(_rate(scenario, disruption_severity=0.0) - _rate("baseline")) < 1e-9


def test_competitor_severity_is_monotone():
    lo = _rate("competitor_launch", disruption_severity=0.2)
    hi = _rate("competitor_launch", disruption_severity=0.9)
    assert hi > lo


@pytest.mark.parametrize("scenario", SCENARIO_TYPES)
def test_every_scenario_is_deterministic(scenario):
    a = generate_dataset(preset(scenario, n_customers=500, seed=9))
    b = generate_dataset(preset(scenario, n_customers=500, seed=9))
    assert a.flat.equals(b.flat)


def test_original_scenarios_unchanged_numbers():
    """Regression guard: churn of the 5 original scenarios (n=3000, seed=42) must not drift."""
    expected = {"baseline": 0.146, "new_product_launch": 0.176, "price_hike": 0.217,
                "promo_heavy": 0.192, "supply_chain_disruption": 0.213}
    for name, val in expected.items():
        assert abs(_rate(name) - val) < 0.0015, name


# ---- product families -------------------------------------------------------------------
def test_product_family_detection():
    assert product_family("Snack Box") == "box"
    assert product_family("Movie Streaming") == "streaming"
    assert product_family("SaaS Platform") == "saas"
    assert product_family("VPN Service") == "saas"
    assert product_family("Podcast Platform") == "streaming"


BOX_WORDS = re.compile(r"\b(box|boxes|tracking|packing slip|delivery|deliveries)\b", re.I)


@pytest.mark.parametrize("product", ["Movie Streaming", "SaaS Platform"])
def test_digital_products_have_no_box_language(product):
    d = generate_dataset(preset("baseline", n_customers=1500, seed=3, product_name=product))
    msgs = d.tables["support_tickets"]["message"]
    assert not msgs.str.contains(BOX_WORDS).any()
    fb = d.tables["subscriptions"]["cancellation_feedback"]
    assert not fb[fb != ""].str.contains(BOX_WORDS).any()
    reasons = set(d.tables["subscriptions"]["churn_reason"].dropna())
    assert not reasons & {"late_deliveries", "repeated_skips"}
    cats = set(d.tables["support_tickets"]["category"])
    assert not cats & {"late_delivery", "missing_item"}


def test_scenario_reasons_appear():
    comp = generate_dataset(preset("competitor_launch", n_customers=3000, seed=42, disruption_severity=1.0))
    assert "competitor_switch" in set(comp.tables["subscriptions"]["churn_reason"].dropna())
    feat = generate_dataset(preset("feature_removal", n_customers=3000, seed=42,
                                   disruption_severity=1.0, promo_share=0.8))
    assert "feature_removed" in set(feat.tables["subscriptions"]["churn_reason"].dropna())


# ---- market / currency ------------------------------------------------------------------
def test_india_market_uses_indian_cities_and_inr():
    d = generate_dataset(preset("baseline", n_customers=800, seed=1, market="India", currency="INR",
                                base_price=899.0))
    c = d.tables["customers"]
    assert set(c["region"]) <= {"North", "South", "East", "West"}
    assert (c["currency"] == "INR").all()
    assert (d.tables["payments"]["currency"] == "INR").all()
    assert c["price"].min() >= 800


def test_bad_market_is_clamped():
    cfg = ScenarioConfig(market="Mars", currency="XYZ")
    assert cfg.market == "US" and cfg.currency == "USD" and cfg.adjustments


# ---- parser -------------------------------------------------------------------------------
def test_parser_competitor_is_not_a_product_launch_or_pet_box():
    cfg = parse_scenario("a competitor launches for our movie streaming service in India").config
    assert cfg.scenario_type == "competitor_launch"
    assert cfg.product_name == "Movie Streaming" and cfg.family == "streaming"
    assert cfg.market == "India" and cfg.currency == "INR"


def test_parser_sets_default_price_for_product():
    assert parse_scenario("churn for a SaaS tool").config.base_price == 29.0
