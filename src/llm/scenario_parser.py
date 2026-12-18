"""Natural language -> ScenarioConfig (+ personas), with a rule-based offline fallback.

The LLM only proposes *configuration*; numbers are clamped by ScenarioConfig, so a bad
completion cannot break the simulator.  One retry with the validation error is attempted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.config import (DEFAULT_PERSONAS, SCENARIO_TYPES, ScenarioConfig, default_price,
                        product_family)
from src.llm.client import LLMClient
from src.llm.text_gen import _extract_json

NL_KEYS = ["scenario_type", "product_name", "n_customers", "n_months", "base_churn_rate",
           "price_hike_pct", "price_hike_month", "promo_share", "promo_discount", "promo_months",
           "disruption_start", "disruption_length", "disruption_severity", "base_price",
           "description", "personas", "market", "currency"]

SYSTEM = (
    "You convert a business scenario description for a subscription company (physical boxes, "
    "streaming video, music, gaming, or SaaS) into a JSON simulation config. "
    "Output ONLY a JSON object. Allowed keys: "
    + ", ".join(NL_KEYS) + ". scenario_type must be one of " + ", ".join(SCENARIO_TYPES) + ". "
    "price_hike_pct is a percent (15 = +15%). base_churn_rate is a fraction 0.02-0.6. "
    "disruption_severity is 0-1. Omit keys the text does not imply. personas is an optional list "
    "of 3-5 objects {name, share, price_sens_shift (-0.3..0.3), engagement_shift (-0.3..0.3), "
    "description}; shares sum to 1. Never include real people or personal data. "
    "For digital products (streaming, gaming, SaaS), use content_library_refresh, competitor_launch, "
    "free_trial_conversion, or feature_removal scenario types as appropriate. "
    "market is US or India; currency is USD or INR (use India/INR when the text mentions India or rupees)."
)


@dataclass
class ParsedScenario:
    config: ScenarioConfig
    mode: str                                   # "llm" | "rules"
    updates: dict = field(default_factory=dict)  # keys the text actually set
    notes: list = field(default_factory=list)


KNOWN_PRODUCTS = {
    # --- physical boxes ---
    "vegan snack": "Vegan Snack Box", "meal kit": "Meal Kit", "beauty": "Beauty Box",
    "snack": "Snack Box", "coffee": "Coffee Box", "pet": "Pet Treat Box", "wine": "Wine Box",
    "skincare": "Skincare Box", "book": "Book Box", "fitness": "Fitness Box",
    "craft": "Craft Box", "kids": "Kids Activity Box", "candle": "Candle Box",
    "tea": "Tea & Wellness Box", "gourmet": "Gourmet Food Box",
    # --- streaming video ---
    "movie streaming": "Movie Streaming", "video streaming": "Video Streaming",
    "streaming platform": "Streaming Platform", "streaming service": "Streaming Service",
    "streaming": "Video Streaming", "netflix": "Video Streaming",
    "tv platform": "TV Streaming Platform", "ott": "OTT Streaming",
    # --- music ---
    "music streaming": "Music Streaming", "music platform": "Music Platform",
    "music": "Music Streaming", "podcast": "Podcast Platform",
    # --- gaming ---
    "gaming": "Gaming Subscription", "game pass": "Game Pass",
    "game subscription": "Game Pass", "cloud gaming": "Cloud Gaming",
    # --- SaaS / software ---
    "saas": "SaaS Platform", "software": "Software Subscription",
    "productivity": "Productivity Suite", "design tool": "Design Platform",
    "cloud storage": "Cloud Storage", "vpn": "VPN Service",
    "news": "News Subscription", "e-learning": "E-Learning Platform",
    "learning": "E-Learning Platform", "education": "E-Learning Platform",
}


def parse_scenario(text: str, client: LLMClient | None = None,
                   base: ScenarioConfig | None = None) -> ParsedScenario:
    base = base or ScenarioConfig()
    if client is not None:
        try:
            return _parse_llm(text, client, base)
        except Exception as exc:  # fall through to rules
            res = _parse_rules(text, base)
            res.notes.append(f"LLM parsing failed ({type(exc).__name__}); used rule-based parser.")
            return res
    return _parse_rules(text, base)


def _parse_llm(text: str, client: LLMClient, base: ScenarioConfig) -> ParsedScenario:
    user, last_err = f"Scenario: {text}", None
    for attempt in range(2):
        raw = client.complete(SYSTEM, user if attempt == 0 else
                              f"{user}\nYour previous answer was invalid ({last_err}). Return valid JSON only.",
                              max_tokens=900, temperature=0.2)
        try:
            data = _extract_json(raw)
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
            data = {k: v for k, v in data.items() if k in NL_KEYS}
            if ("product_name" in data or "currency" in data) and "base_price" not in data:
                fam = product_family(data.get("product_name", base.product_name))
                data["base_price"] = default_price(fam, data.get("currency", base.currency))
            cfg = ScenarioConfig.from_dict(data, base=base)
            notes = [f"Adjusted: {a}" for a in cfg.adjustments]
            return ParsedScenario(cfg, "llm", data, notes)
        except Exception as exc:
            last_err = str(exc)[:120]
    raise ValueError(last_err)


def _parse_rules(text: str, base: ScenarioConfig) -> ParsedScenario:
    t = text.lower()
    upd: dict = {}
    notes: list[str] = []

    hike = re.search(r"(\d+(?:\.\d+)?)\s*%", t)
    is_hike = bool(re.search(r"price (hike|increase|rise)|raise[sd]? (the )?price|increase[sd]? (the )?price|\bhike\b", t))
    is_supply = bool(re.search(r"supply|disruption|shortage|logistic|delay|courier", t))
    is_promo = bool(re.search(r"promo|discount|coupon|bogo|free trial|sale", t))
    is_launch = bool(re.search(r"\blaunch|new product|new line|new box|new service", t))
    is_content = bool(re.search(r"content (refresh|update|overhaul|catalogue)|new (titles|shows|movies|library|catalogue)", t))
    is_competitor = bool(re.search(r"competitor|rival|alternative|market entrant|new entrant|competition", t))
    is_trial = bool(re.search(r"free trial|trial conversion|trial to paid|freemium|convert trial", t))
    is_feature_removal = bool(re.search(r"remov(e|ed|ing) (feature|plan|tier)|feature (cut|gone|removed)|plan (discontinu|eliminat|remov)", t))

    # specific scenarios first, the generic "launch" last ("competitor launches" is not a product launch)
    hits = [n for n, f in (
        ("price_hike", is_hike),
        ("feature_removal", is_feature_removal),
        ("free_trial_conversion", is_trial),
        ("content_library_refresh", is_content),
        ("competitor_launch", is_competitor),
        ("supply_chain_disruption", is_supply),
        ("promo_heavy", is_promo),
        ("new_product_launch", is_launch),
    ) if f]
    if hits:
        upd["scenario_type"] = hits[0]
        if len(hits) > 1:
            notes.append(f"Several scenarios mentioned {hits}; simulating '{hits[0]}' (one at a time).")
    if upd.get("scenario_type") == "price_hike" and hike:
        upd["price_hike_pct"] = float(hike.group(1))
    if upd.get("scenario_type") == "promo_heavy" and hike:
        upd["promo_discount"] = float(hike.group(1)) / 100
    if upd.get("scenario_type") == "supply_chain_disruption":
        upd["disruption_severity"] = 0.8 if re.search(r"severe|major|serious|big", t) else \
            0.3 if re.search(r"mild|minor|small", t) else 0.5

    m = re.search(r"(?:month|from month|after month)\s*(\d+)", t)
    if m and upd.get("scenario_type") == "price_hike":
        upd["price_hike_month"] = int(m.group(1))
    m = re.search(r"([\d,]+(?:\.\d+)?)\s*(k)?\s*(?:customers|subscribers|users)", t)
    if m:
        val = float(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)
        upd["n_customers"] = int(val)
    m = re.search(r"(?:over|for|across)\s+(\d+)\s+months|(\d+)[- ]month", t)
    if m:
        upd["n_months"] = int(m.group(1) or m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:base\s*)?churn|churn(?:\s*rate)?\s*(?:of|at|around)\s*(\d+(?:\.\d+)?)\s*%", t)
    if m:
        upd["base_churn_rate"] = float(m.group(1) or m.group(2)) / 100

    for key, name in KNOWN_PRODUCTS.items():   # ordered: specific first; whole-word match
        if re.search(rf"\b{re.escape(key)}s?\b", t):
            upd["product_name"] = name
            break
    else:
        pm = re.search(r"(?:on|for|of)\s+(?:a|an|the)?\s*(?:new\s+)?([a-z][a-z\- ]{2,25}?)\s+box", t)
        if pm:
            upd["product_name"] = pm.group(1).title() + " Box"

    if re.search(r"\bindia\b|\bindian\b|\binr\b|rupee|₹", t):
        upd["market"], upd["currency"] = "India", "INR"
    elif re.search(r"\busa?\b|united states|\busd\b|dollar", t):
        upd["market"], upd["currency"] = "US", "USD"
    if "product_name" in upd and "base_price" not in upd:   # sensible list price for the product
        cur = upd.get("currency", base.currency)
        upd["base_price"] = default_price(product_family(upd["product_name"]), cur)
    elif ("currency" in upd) and "base_price" not in upd:
        upd["base_price"] = default_price(product_family(base.product_name), upd["currency"])

    personas = [dict(p) for p in DEFAULT_PERSONAS]
    # Physical box product tuning
    if any(w in t for w in ("vegan", "health", "fitness", "organic")):
        personas[2]["share"], personas[0]["share"] = 0.40, 0.20
        notes.append("Health-oriented product: more Wellness Enthusiasts in the persona mix.")
    if any(w in t for w in ("budget", "cheap", "value", "promo", "discount")):
        personas[0]["share"] = 0.45
    # Digital product persona overrides are handled automatically in ScenarioConfig.__post_init__
    # via PRODUCT_PERSONA_MAP when product_name contains a recognised keyword.
    upd["personas"] = personas
    upd["description"] = text.strip()[:240]
    cfg = ScenarioConfig.from_dict(upd, base=base)
    notes += [f"Adjusted: {a}" for a in cfg.adjustments]
    return ParsedScenario(cfg, "rules", upd, notes)
