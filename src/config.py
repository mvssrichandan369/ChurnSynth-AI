"""Scenario configuration for ChurnSynth AI.

A single dataclass (`ScenarioConfig`) describes *everything* needed to reproduce a
dataset.  Every field is clamped to a safe range in ``__post_init__`` so that values
coming from the UI, a config file or an LLM can never crash the simulator.

Design note: we use a plain dataclass (not pydantic) to keep installation minimal;
clamping + an ``adjustments`` log give the same "validated config" guarantee.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

SCENARIO_TYPES = (
    "baseline",
    "new_product_launch",
    "price_hike",
    "promo_heavy",
    "supply_chain_disruption",
    # --- digital / streaming scenarios ---
    "content_library_refresh",   # major catalogue update (boosts engagement, lowers churn)
    "competitor_launch",         # rival enters market (raises price_sens, boosts churn)
    "free_trial_conversion",     # large free-trial cohort converting to paid
    "feature_removal",           # popular feature/plan tier removed (raises churn)
)

# Customer archetypes.  Shifts are added to latent traits (see generator/customers.py).
DEFAULT_PERSONAS: list[dict[str, Any]] = [
    {"name": "Budget Bargain-Hunter", "share": 0.30, "price_sens_shift": 0.20,
     "engagement_shift": -0.05,
     "description": "Joins for deals, compares prices constantly, leaves when discounts end."},
    {"name": "Busy Professional", "share": 0.30, "price_sens_shift": -0.05,
     "engagement_shift": -0.05,
     "description": "Values convenience, skips boxes when schedule is hectic, hates late deliveries."},
    {"name": "Health & Wellness Enthusiast", "share": 0.25, "price_sens_shift": -0.05,
     "engagement_shift": 0.15,
     "description": "Loves customising boxes, highly engaged, loyal if quality stays high."},
    {"name": "Curious Explorer / Gifter", "share": 0.15, "price_sens_shift": 0.05,
     "engagement_shift": 0.0,
     "description": "Tries the product out of curiosity or for gifting; mixed loyalty."},
]

# Persona packs for specific product categories — override DEFAULT_PERSONAS when product matches.
STREAMING_PERSONAS: list[dict[str, Any]] = [
    {"name": "Binge-Watcher", "share": 0.35, "price_sens_shift": -0.05,
     "engagement_shift": 0.20,
     "description": "Watches 10+ hours a week, deeply attached to exclusive content."},
    {"name": "Casual Viewer", "share": 0.30, "price_sens_shift": 0.10,
     "engagement_shift": -0.10,
     "description": "Watches occasionally; cancels when nothing new interests them."},
    {"name": "Price-Sensitive Switcher", "share": 0.20, "price_sens_shift": 0.25,
     "engagement_shift": -0.05,
     "description": "Juggles multiple streaming services; drops the most expensive one first."},
    {"name": "Family Account Holder", "share": 0.15, "price_sens_shift": -0.10,
     "engagement_shift": 0.15,
     "description": "Uses a shared plan; churns only when price hikes are steep or profiles limited."},
]

MUSIC_PERSONAS: list[dict[str, Any]] = [
    {"name": "Daily Commuter Listener", "share": 0.35, "price_sens_shift": 0.05,
     "engagement_shift": 0.10,
     "description": "Uses music to commute; highly habitual, low churn unless ad experience worsens."},
    {"name": "Audiophile", "share": 0.20, "price_sens_shift": -0.15,
     "engagement_shift": 0.25,
     "description": "Pays for high-quality audio; churns only on quality degradation."},
    {"name": "Casual Free-Tier Converter", "share": 0.30, "price_sens_shift": 0.20,
     "engagement_shift": 0.00,
     "description": "Converted from free tier; price-sensitive and may revert to free."},
    {"name": "Playlist Curator", "share": 0.15, "price_sens_shift": -0.05,
     "engagement_shift": 0.15,
     "description": "Builds playlists and follows artists; moderate loyalty, churns on UX degradation."},
]

GAMING_PERSONAS: list[dict[str, Any]] = [
    {"name": "Hardcore Gamer", "share": 0.25, "price_sens_shift": -0.10,
     "engagement_shift": 0.30,
     "description": "Plays daily; churns only when the game library shrinks or quality drops."},
    {"name": "Casual Mobile Gamer", "share": 0.35, "price_sens_shift": 0.15,
     "engagement_shift": -0.05,
     "description": "Plays a few hours a week; price-sensitive and easily churned by poor content."},
    {"name": "Deal Hunter", "share": 0.25, "price_sens_shift": 0.25,
     "engagement_shift": -0.10,
     "description": "Subscribed during a sale; will cancel at full price or when backlog is complete."},
    {"name": "Social / Multiplayer Fan", "share": 0.15, "price_sens_shift": -0.05,
     "engagement_shift": 0.15,
     "description": "Plays with friends; churns when their friend group leaves."},
]

SAAS_PERSONAS: list[dict[str, Any]] = [
    {"name": "Power User", "share": 0.25, "price_sens_shift": -0.15,
     "engagement_shift": 0.30,
     "description": "Uses the tool daily for core workflows; highly retained unless a competitor offers more."},
    {"name": "Occasional User", "share": 0.30, "price_sens_shift": 0.10,
     "engagement_shift": -0.15,
     "description": "Logs in sporadically; doesn't feel value, churns during annual renewal."},
    {"name": "SMB Owner", "share": 0.25, "price_sens_shift": 0.15,
     "engagement_shift": 0.05,
     "description": "Runs a small business; churns when cash-flow tightens or ROI is unclear."},
    {"name": "Enterprise Evaluator", "share": 0.20, "price_sens_shift": -0.05,
     "engagement_shift": 0.10,
     "description": "Trialling for a team; either expands or cancels based on internal approval."},
]

# Map lowercase keywords in product_name -> persona list to auto-select.
PRODUCT_PERSONA_MAP: dict[str, list[dict[str, Any]]] = {
    "streaming": STREAMING_PERSONAS,
    "netflix": STREAMING_PERSONAS,
    "video": STREAMING_PERSONAS,
    "movie": STREAMING_PERSONAS,
    "film": STREAMING_PERSONAS,
    "tv": STREAMING_PERSONAS,
    "music": MUSIC_PERSONAS,
    "podcast": MUSIC_PERSONAS,
    "audio": MUSIC_PERSONAS,
    "gaming": GAMING_PERSONAS,
    "game": GAMING_PERSONAS,
    "esports": GAMING_PERSONAS,
    "saas": SAAS_PERSONAS,
    "software": SAAS_PERSONAS,
    "tool": SAAS_PERSONAS,
    "app": SAAS_PERSONAS,
    "cloud": SAAS_PERSONAS,
}


# ---------------------------------------------------------------------------
# Product families, markets, default prices (used by generator, text and UI)
# ---------------------------------------------------------------------------
FAMILIES = ("box", "streaming", "saas")
FAMILY_LABELS = {"box": "Subscription Box", "streaming": "Streaming & Digital",
                 "saas": "SaaS / Software"}
_STREAMING_WORDS = {"streaming", "netflix", "video", "movie", "movies", "film", "tv", "ott",
                    "music", "podcast", "audio", "gaming", "game", "games", "esports", "news"}
_SAAS_WORDS = {"saas", "software", "tool", "tools", "cloud", "vpn", "learning", "education",
               "productivity", "design", "platform", "app"}

MARKETS = ("US", "India")
CURRENCIES = ("USD", "INR")
CURRENCY_SYMBOL = {"USD": "$", "INR": "\u20b9"}
DEFAULT_PRICES = {
    "USD": {"box": 39.99, "streaming": 12.99, "saas": 29.0},
    "INR": {"box": 899.0, "streaming": 299.0, "saas": 999.0},
}

# UI catalogue: family -> {display category: product name}
PRODUCT_CATALOG: dict[str, dict[str, str]] = {
    "box": {"Snack Box": "Snack Box", "Meal Kit": "Meal Kit", "Beauty Box": "Beauty Box",
            "Coffee Box": "Coffee Box", "Pet Treat Box": "Pet Treat Box", "Book Box": "Book Box",
            "Wine Box": "Wine Box", "Fitness Box": "Fitness Box"},
    "streaming": {"Movie Streaming": "Movie Streaming", "Music Streaming": "Music Streaming",
                  "Gaming Subscription": "Gaming Subscription", "News Subscription": "News Subscription",
                  "Podcast Platform": "Podcast Platform", "OTT / TV": "OTT Streaming"},
    "saas": {"SaaS Platform": "SaaS Platform", "E-Learning": "E-Learning Platform",
             "Cloud Storage": "Cloud Storage", "VPN Service": "VPN Service",
             "Design Tool": "Design Platform", "Productivity": "Productivity Suite"},
}


def product_family(name: str) -> str:
    """'box' | 'streaming' | 'saas' from a free-text product name (word-based match)."""
    import re
    words = set(re.findall(r"[a-z0-9]+", str(name).lower()))
    if "box" in words or "kit" in words:
        return "box"
    if words & _STREAMING_WORDS:
        return "streaming"
    if words & _SAAS_WORDS:
        return "saas"
    return "box"


def default_price(family: str, currency: str = "USD") -> float:
    return DEFAULT_PRICES.get(currency, DEFAULT_PRICES["USD"]).get(family, 39.99)

# name -> (min, max)
BOUNDS: dict[str, tuple[float, float]] = {
    "n_customers": (200, 200_000),
    "n_months": (8, 48),
    "base_churn_rate": (0.02, 0.60),
    "base_price": (5.0, 50_000.0),
    "price_hike_pct": (0.0, 100.0),
    "promo_share": (0.0, 1.0),
    "promo_discount": (0.05, 0.70),
    "promo_months": (1, 6),
    "disruption_length": (1, 6),
    "disruption_severity": (0.0, 1.0),
    "seasonality_amp": (0.0, 0.8),
    "obs_window": (1, 6),
    "label_horizon": (1, 6),
    "seed": (0, 2**31 - 1),
}
_INT_FIELDS = {"n_customers", "n_months", "promo_months", "disruption_length",
               "obs_window", "label_horizon", "seed", "price_hike_month", "disruption_start"}


@dataclass
class ScenarioConfig:
    # ---- population / time -------------------------------------------------
    n_customers: int = 5000
    n_months: int = 18
    seed: int = 42
    start_date: str = "2024-01-01"
    product_name: str = "Snack Box"
    base_price: float = 39.99            # monthly list price of the monthly plan (in `currency`)
    market: str = "US"                   # US | India  (city / region set)
    currency: str = "USD"                # USD | INR   (label + price scale)
    # ---- churn calibration -------------------------------------------------
    # Target share of ML rows with churned=1 *before* scenario shocks are applied.
    # This is the "class imbalance" control (0.05 => 5% positives).
    base_churn_rate: float = 0.15
    seasonality_amp: float = 0.25
    # ---- scenario ----------------------------------------------------------
    scenario_type: str = "baseline"
    price_hike_pct: float = 15.0          # percent
    price_hike_month: int = 9             # month index (0-based) when hike starts
    promo_share: float = 0.60             # share of discounted customers (promo_heavy)
    promo_discount: float = 0.30          # fraction off during promo
    promo_months: int = 3
    disruption_start: int = 8
    disruption_length: int = 3
    disruption_severity: float = 0.5
    # ---- prediction framing ------------------------------------------------
    obs_window: int = 3                   # months of history used as features
    label_horizon: int = 2                # churn within next H months => churned=1
    # ---- GenAI-provided extras --------------------------------------------
    personas: list = field(default_factory=lambda: [dict(p) for p in DEFAULT_PERSONAS])
    description: str = ""
    adjustments: list = field(default_factory=list, repr=False, compare=False)

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.adjustments = []
        if self.market not in MARKETS:
            self.adjustments.append(f"market '{self.market}' -> 'US'")
            self.market = "US"
        if self.currency not in CURRENCIES:
            self.adjustments.append(f"currency '{self.currency}' -> 'USD'")
            self.currency = "USD"
        if self.scenario_type not in SCENARIO_TYPES:
            self.adjustments.append(f"scenario_type '{self.scenario_type}' -> 'baseline'")
            self.scenario_type = "baseline"
        # Auto-assign product-appropriate personas if still using defaults
        if self.personas == [dict(p) for p in DEFAULT_PERSONAS]:
            pname_lower = self.product_name.lower()
            for kw, persona_list in PRODUCT_PERSONA_MAP.items():
                if kw in pname_lower:
                    self.personas = [dict(p) for p in persona_list]
                    break
        for name, (lo, hi) in BOUNDS.items():
            value = getattr(self, name)
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = lo
            clamped = min(max(value, lo), hi)
            if clamped != value:
                self.adjustments.append(f"{name}: {value} -> {clamped}")
            setattr(self, name, int(clamped) if name in _INT_FIELDS else clamped)
        # the time axis must be long enough for window + horizon + some history
        min_months = self.obs_window + self.label_horizon + 4
        if self.n_months < min_months:
            self.adjustments.append(f"n_months: {self.n_months} -> {min_months}")
            self.n_months = min_months
        last = self.n_months - 1
        self.price_hike_month = int(min(max(int(self.price_hike_month), 1), last))
        self.disruption_start = int(min(max(int(self.disruption_start), 0), last))
        self.personas = _clean_personas(self.personas)

    @property
    def family(self) -> str:
        return product_family(self.product_name)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("adjustments", None)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, base: "ScenarioConfig | None" = None):
        """Build a config from a (possibly messy) dict; unknown keys are ignored."""
        merged = (base or cls()).to_dict()
        valid = {f.name for f in fields(cls)} - {"adjustments"}
        for k, v in (data or {}).items():
            if k in valid and v is not None:
                merged[k] = v
        return cls(**merged)

    def with_updates(self, **kw) -> "ScenarioConfig":
        return replace(self, **kw)


def _clean_personas(personas: Any) -> list[dict[str, Any]]:
    """Sanitise persona list: clamp shifts, normalise shares to sum to 1."""
    out: list[dict[str, Any]] = []
    for p in personas or []:
        if not isinstance(p, dict):
            continue
        try:
            share = max(float(p.get("share", 0.0)), 0.0)
            ps = min(max(float(p.get("price_sens_shift", 0.0)), -0.3), 0.3)
            es = min(max(float(p.get("engagement_shift", 0.0)), -0.3), 0.3)
        except (TypeError, ValueError):
            continue
        out.append({"name": str(p.get("name", "Persona"))[:60], "share": share,
                    "price_sens_shift": ps, "engagement_shift": es,
                    "description": str(p.get("description", ""))[:240]})
    total = sum(p["share"] for p in out)
    if not out or total <= 0:
        return [dict(p) for p in DEFAULT_PERSONAS]
    for p in out:
        p["share"] = p["share"] / total
    return out[:8]


def preset(name: str, **overrides) -> ScenarioConfig:
    """Convenience presets used by the UI and tests."""
    base = {
        "baseline": {},
        "new_product_launch": {"scenario_type": "new_product_launch"},
        "price_hike": {"scenario_type": "price_hike", "price_hike_pct": 15.0},
        "promo_heavy": {"scenario_type": "promo_heavy", "promo_share": 0.6},
        "supply_chain_disruption": {"scenario_type": "supply_chain_disruption",
                                    "disruption_severity": 0.7},
        "content_library_refresh": {"scenario_type": "content_library_refresh"},
        "competitor_launch": {"scenario_type": "competitor_launch"},
        "free_trial_conversion": {"scenario_type": "free_trial_conversion",
                                  "promo_share": 0.4, "promo_discount": 0.5},
        "feature_removal": {"scenario_type": "feature_removal"},
    }[name]
    return ScenarioConfig(**{**base, **overrides})
