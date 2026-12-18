"""Scenario shocks: small, composable modifiers applied on top of the base simulation.

Each function answers one question for the lifecycle engine, so adding a new scenario
means adding a branch here -- the engine itself does not change.

Baseline churn is *calibrated without these shocks*, so the scenario's impact shows up
as a measurable lift over the base churn rate (this is deliberate and defensible).
"""
from __future__ import annotations

import numpy as np

from src.config import ScenarioConfig

# Default (non-promo-heavy) first-order discount parameters.
DEFAULT_DISCOUNT_FRAC = 0.15
DEFAULT_PROMO_MONTHS = 2


def hike_fraction(cfg: ScenarioConfig, m: int) -> float:
    """Active price increase as a fraction (0.15 = +15%) in calendar month m."""
    if cfg.scenario_type == "price_hike" and m >= cfg.price_hike_month:
        return cfg.price_hike_pct / 100.0
    return 0.0


def price_multiplier(cfg: ScenarioConfig, m: int) -> float:
    return 1.0 + hike_fraction(cfg, m)


def late_boost(cfg: ScenarioConfig, m: int) -> float:
    """Extra probability that a delivery is late."""
    boost = 0.0
    if cfg.scenario_type == "supply_chain_disruption":
        if cfg.disruption_start <= m < cfg.disruption_start + cfg.disruption_length:
            boost += 0.45 * cfg.disruption_severity
    if cfg.scenario_type == "new_product_launch" and m < 3:
        boost += 0.04  # launch logistics teething problems
    return boost


def support_load(cfg: ScenarioConfig, m: int) -> float:
    """Multiplier on support resolution time (overloaded support => slower)."""
    load = 1.0
    if cfg.scenario_type == "supply_chain_disruption":
        if cfg.disruption_start <= m < cfg.disruption_start + cfg.disruption_length + 1:
            load += 1.0 * cfg.disruption_severity
    if cfg.scenario_type == "new_product_launch" and m < 3:
        load += 0.3
    return load


def launch_bump(cfg: ScenarioConfig, k: np.ndarray) -> np.ndarray:
    """Extra early-tenure churn logit for a brand-new product (decays with tenure k)."""
    if cfg.scenario_type != "new_product_launch":
        return np.zeros_like(k, dtype=float)
    return 0.9 * np.exp(-k / 2.5)


def discount_params(cfg: ScenarioConfig) -> tuple[float, int]:
    """(discount fraction, number of discounted months)."""
    if cfg.scenario_type in ("promo_heavy", "free_trial_conversion"):
        return cfg.promo_discount, cfg.promo_months
    return DEFAULT_DISCOUNT_FRAC, DEFAULT_PROMO_MONTHS


def trait_shifts(cfg: ScenarioConfig) -> dict[str, float]:
    """Population-level shifts in latent traits caused by the scenario."""
    if cfg.scenario_type == "new_product_launch":
        return {"sat_base": -0.05, "noise_mult": 1.4, "discount_engagement": -0.08}
    if cfg.scenario_type in ("promo_heavy", "free_trial_conversion"):
        return {"sat_base": 0.0, "noise_mult": 1.0, "discount_engagement": -0.12}
    return {"sat_base": 0.0, "noise_mult": 1.0, "discount_engagement": -0.08}


# ---------------------------------------------------------------------------
# Digital / streaming / SaaS shocks.  All hooks return exact zeros for the other
# scenarios, so the original five scenarios are numerically unchanged.
#   disruption_start    -> month the event happens
#   disruption_severity -> strength of the event (0..1)
#   promo_share         -> share of customers hit (feature_removal) / in trial (free trial)
# ---------------------------------------------------------------------------
def affected_flags(cfg: ScenarioConfig, n: int) -> np.ndarray:
    """Which customers lose the feature (feature_removal). Own RNG: never touches main streams."""
    if cfg.scenario_type != "feature_removal":
        return np.zeros(n, dtype=bool)
    return np.random.default_rng(cfg.seed + 7919).random(n) < cfg.promo_share


def _since(cfg: ScenarioConfig, m: int) -> int:
    return m - cfg.disruption_start


def engagement_boost(cfg: ScenarioConfig, m: int) -> float:
    """Added to the engagement target (content refresh: new catalogue -> more usage)."""
    if cfg.scenario_type == "content_library_refresh":
        d = _since(cfg, m)
        if d >= 0:
            return 0.25 * cfg.disruption_severity * float(np.exp(-d / 5.0))
    return 0.0


def event_logit(cfg: ScenarioConfig, m: int, k: np.ndarray, ps: np.ndarray,
                disc: np.ndarray, affected: np.ndarray) -> np.ndarray:
    """Extra churn logit per customer from the digital scenarios (zeros otherwise)."""
    out = np.zeros(len(ps), dtype=float)
    t, sev = cfg.scenario_type, cfg.disruption_severity
    d = _since(cfg, m)
    if t == "competitor_launch" and d >= 0:
        ramp = min(1.0, (d + 1) / 3.0)                    # competitor gains share over ~3 months
        out += ramp * sev * (0.6 + 1.6 * ps)              # price-sensitive customers defect first
    elif t == "content_library_refresh" and d >= 0:
        out -= 2.2 * sev * float(np.exp(-d / 5.0))        # fresh content lowers churn, decaying
    elif t == "feature_removal" and d >= 0:
        out += affected * (2.2 * sev * float(np.exp(-d / 6.0)))
    elif t == "free_trial_conversion":
        trial = disc.astype(float)
        out += trial * (0.9 * np.exp(-k / 2.5) + 0.7 * (k == cfg.promo_months))
    return out


def sat_shock(cfg: ScenarioConfig, m: int, affected: np.ndarray) -> np.ndarray | float:
    """One-off satisfaction drop for customers hit by a feature removal."""
    if cfg.scenario_type == "feature_removal" and m == cfg.disruption_start:
        return affected * (0.25 * cfg.disruption_severity)
    return 0.0


def reason_terms(cfg: ScenarioConfig, m: int, ps: np.ndarray, affected: np.ndarray) -> tuple:
    """(competitor_term, feature_term) used only to label *why* a customer churned."""
    n = len(ps)
    d = _since(cfg, m)
    comp = np.zeros(n); feat = np.zeros(n)
    if cfg.scenario_type == "competitor_launch" and d >= 0:
        comp = min(1.0, (d + 1) / 3.0) * cfg.disruption_severity * (0.6 + 1.6 * ps)
    if cfg.scenario_type == "feature_removal" and d >= 0:
        feat = affected * (2.2 * cfg.disruption_severity * float(np.exp(-d / 6.0)))
    return comp, feat
