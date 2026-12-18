"""End-to-end pipeline: config -> calibrated simulation -> relational tables + ML table."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from src.config import ScenarioConfig
from src.generator.customers import make_customers
from src.generator.features import build_flat_table, expected_label_rate
from src.generator.tables import build_tables
from src.llm.text_gen import TextGenerator
from src.simulator.hazard import calibrate_intercept
from src.simulator.lifecycle import SimResult, simulate


@dataclass
class Dataset:
    cfg: ScenarioConfig
    tables: dict
    latent: pd.DataFrame            # simulator internals (ground truth; NOT for modelling)
    sim: SimResult
    meta: dict = field(default_factory=dict)

    @property
    def flat(self) -> pd.DataFrame:
        return self.tables["ml_flat"]


def generate_dataset(cfg: ScenarioConfig, text_gen: TextGenerator | None = None) -> Dataset:
    """Deterministic for a given (cfg, seed). RNG streams: seed (customers), seed+1 (sim),
    seed+2 (cutoffs), seed+3 (text)."""
    seed = cfg.seed
    customers, latent = make_customers(cfg, np.random.default_rng(seed))

    # Calibrate intercept on the *neutral* (no-shock) world so scenarios show up as lift.
    neutral = replace(cfg, scenario_type="baseline")
    c0, l0 = (customers, latent) if cfg.scenario_type == "baseline" else \
        make_customers(neutral, np.random.default_rng(seed))
    signup0 = l0["signup_month"].to_numpy(int)

    def objective(b0: float) -> float:
        sim0 = simulate(neutral, c0, l0, b0, np.random.default_rng(seed + 1))
        return expected_label_rate(sim0, neutral, signup0)

    b0, base_rate, _ = calibrate_intercept(objective, cfg.base_churn_rate)

    sim = simulate(cfg, customers, latent, b0, np.random.default_rng(seed + 1))
    flat = build_flat_table(cfg, customers, latent, sim, np.random.default_rng(seed + 2))
    text_gen = text_gen or TextGenerator(None, cfg.product_name, family=cfg.family)
    tables = build_tables(cfg, customers, latent, sim, text_gen, np.random.default_rng(seed + 3))
    tables["ml_flat"] = flat
    meta = {"b0": b0, "calibrated_baseline_rate": base_rate,
            "achieved_rate": float(flat["churned"].mean()), "n_ml_rows": len(flat),
            "text_mode": text_gen.mode, "last_month": str(pd.Period(cfg.start_date, "M") + cfg.n_months - 1),
            "adjustments": cfg.adjustments}
    return Dataset(cfg, tables, latent, sim, meta)
