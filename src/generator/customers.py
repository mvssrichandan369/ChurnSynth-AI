"""Customer factory: demographics, plan, price, discount + hidden latent traits.

Latent traits (never exported as ML features) drive behaviour in the simulator:
  price_sens  - how strongly price changes / promo expiry push the customer to leave
  engagement  - baseline appetite for the product (logins, customisation, few skips)
  sat_base    - baseline satisfaction (resilience to bad experiences)
  pay_risk    - propensity for card/payment failures
Observed columns are only *imperfect proxies* for these traits (channel, age, discount),
which is what keeps the achievable ML accuracy realistic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ScenarioConfig
from src.simulator import scenarios as sc
from src.simulator.scenarios import trait_shifts

# name: (probability, discount_prob, price_sens_shift, engagement_shift, annual_boost)
CHANNELS = {
    "organic_search": (0.22, 0.12, -0.03, 0.05, 0.04),
    "paid_social":    (0.22, 0.35, 0.08, -0.05, -0.04),
    "referral":       (0.14, 0.15, -0.08, 0.10, 0.06),
    "influencer":     (0.12, 0.40, 0.06, -0.03, -0.03),
    "email_campaign": (0.12, 0.25, 0.00, 0.00, 0.02),
    "affiliate":      (0.10, 0.45, 0.10, -0.08, -0.05),
    "marketplace":    (0.08, 0.30, 0.04, -0.02, -0.02),
}
# Edit this list to localise (e.g. Indian metros). name: (region, weight, logistics_late_penalty)
CITIES = {
    "New York": ("Northeast", 1.6, 0.02), "Boston": ("Northeast", 0.7, 0.01),
    "Chicago": ("Midwest", 1.2, 0.01), "Minneapolis": ("Midwest", 0.5, 0.00),
    "Columbus": ("Midwest", 0.5, 0.00), "Houston": ("South", 1.1, 0.02),
    "Atlanta": ("South", 0.9, 0.015), "Miami": ("South", 0.8, 0.025),
    "Austin": ("South", 0.7, 0.01), "Raleigh": ("South", 0.4, 0.00),
    "Phoenix": ("West", 0.8, 0.03), "Denver": ("West", 0.7, 0.02),
    "Los Angeles": ("West", 1.5, 0.03), "Seattle": ("West", 0.8, 0.01),
    "Portland": ("West", 0.5, 0.01), "Salt Lake City": ("West", 0.4, 0.02),
}
# India metros. name: (region, weight, logistics_late_penalty)
INDIA_CITIES = {
    "Mumbai": ("West", 1.6, 0.02), "Pune": ("West", 0.8, 0.01), "Ahmedabad": ("West", 0.6, 0.015),
    "Delhi": ("North", 1.7, 0.025), "Gurugram": ("North", 0.6, 0.015), "Jaipur": ("North", 0.4, 0.02),
    "Lucknow": ("North", 0.4, 0.025), "Bengaluru": ("South", 1.6, 0.015), "Hyderabad": ("South", 1.1, 0.015),
    "Chennai": ("South", 1.0, 0.02), "Vijayawada": ("South", 0.4, 0.02), "Kochi": ("South", 0.4, 0.015),
    "Kolkata": ("East", 1.0, 0.03), "Bhubaneswar": ("East", 0.3, 0.02),
}
CITY_SETS = {"US": CITIES, "India": INDIA_CITIES}
PLANS = ("monthly", "quarterly", "annual")
PLAN_TERM = {"monthly": 1, "quarterly": 3, "annual": 12}


def _plan_price(plan: str, base: float) -> float:
    if plan == "monthly":
        return round(base, 2)
    if plan == "quarterly":
        return round(base * 3 * 0.93, 2)   # 7% off per month
    return round(base * 12 * 0.85, 2)       # 15% off per month


def make_customers(cfg: ScenarioConfig, rng: np.random.Generator):
    """Return (customers_df, latent_df). Same length / order; joined by position."""
    n, T = cfg.n_customers, cfg.n_months
    shifts = trait_shifts(cfg)

    # --- demographics ------------------------------------------------------
    age = np.clip(rng.normal(34, 10, n), 18, 75).round().astype(int)
    gender = rng.choice(["Female", "Male", "Non-binary"], size=n, p=[0.55, 0.41, 0.04])
    cities = CITY_SETS.get(cfg.market, CITIES)
    city_names = list(cities)
    cw = np.array([cities[c][1] for c in city_names]); cw = cw / cw.sum()
    city = rng.choice(city_names, size=n, p=cw)
    region = np.array([cities[c][0] for c in city])
    logistics = np.array([cities[c][2] for c in city])

    # --- acquisition + plan ------------------------------------------------
    ch_names = list(CHANNELS)
    cp = np.array([CHANNELS[c][0] for c in ch_names])
    channel = rng.choice(ch_names, size=n, p=cp / cp.sum())
    ch_idx = np.array([ch_names.index(c) for c in channel])
    disc_p = np.array([CHANNELS[c][1] for c in ch_names])[ch_idx]
    if cfg.scenario_type in ("promo_heavy", "free_trial_conversion"):
        disc_p = np.full(n, cfg.promo_share)
    discount_used = rng.random(n) < disc_p

    boost = np.array([CHANNELS[c][4] for c in ch_names])[ch_idx]
    plan_p = np.stack([np.full(n, 0.55) - boost, np.full(n, 0.30), np.full(n, 0.15) + boost], axis=1)
    plan_p = np.clip(plan_p, 0.02, None); plan_p /= plan_p.sum(axis=1, keepdims=True)
    cum = plan_p.cumsum(axis=1)
    plan_i = (rng.random(n)[:, None] > cum).sum(axis=1).clip(0, 2)
    plan = np.array(PLANS)[plan_i]
    term = np.array([PLAN_TERM[p] for p in plan])
    price = np.array([_plan_price(p, cfg.base_price) for p in plan])

    # --- personas + latent traits -------------------------------------------
    personas = cfg.personas
    shares = np.array([p["share"] for p in personas]); shares /= shares.sum()
    pidx = rng.choice(len(personas), size=n, p=shares)
    p_ps = np.array([p["price_sens_shift"] for p in personas])[pidx]
    p_en = np.array([p["engagement_shift"] for p in personas])[pidx]
    c_ps = np.array([CHANNELS[c][2] for c in ch_names])[ch_idx]
    c_en = np.array([CHANNELS[c][3] for c in ch_names])[ch_idx]

    price_sens = np.clip(rng.beta(2, 3, n) + c_ps + p_ps - 0.003 * (age - 35)
                         + 0.05 * discount_used, 0.02, 0.98)
    engagement = np.clip(rng.beta(3, 2.5, n) + c_en + p_en
                         + shifts["discount_engagement"] * discount_used, 0.05, 0.95)
    sat_base = np.clip(rng.beta(5, 2, n) + shifts["sat_base"], 0.10, 0.98)
    pay_risk = rng.beta(1, 15, n)
    boxes_pm = rng.choice([1, 2, 4], size=n, p=[0.30, 0.30, 0.40])

    # --- signup timing (ramping acquisition) ----------------------------------
    span = max(1, T - cfg.obs_window - cfg.label_horizon + 1)
    w = 1 + 0.5 * np.arange(span) / span
    signup_month = rng.choice(span, size=n, p=w / w.sum())
    day = rng.integers(1, 29, n)
    start = pd.Timestamp(cfg.start_date)
    month_starts = pd.period_range(start, periods=T, freq="M").to_timestamp()
    signup_date = month_starts[signup_month] + pd.to_timedelta(day - 1, unit="D")

    ids = np.array([f"C{i:06d}" for i in range(1, n + 1)])
    customers = pd.DataFrame({
        "customer_id": ids, "age": age, "gender": gender, "city": city, "region": region,
        "signup_date": signup_date, "acquisition_channel": channel, "plan_type": plan,
        "price": price, "currency": cfg.currency, "discount_used": discount_used,
    })
    latent = pd.DataFrame({
        "customer_id": ids, "persona": np.array([p["name"] for p in personas])[pidx],
        "price_sens": price_sens, "engagement": engagement, "sat_base": sat_base,
        "pay_risk": pay_risk, "boxes_pm": boxes_pm, "logistics": logistics,
        "term": term, "monthly_equiv": price / term, "signup_month": signup_month,
        "billing_day": day, "affected": sc.affected_flags(cfg, n),
    })
    return customers, latent
