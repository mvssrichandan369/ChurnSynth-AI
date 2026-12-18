"""Snapshot-based flat ML table (one row per customer).

Leakage prevention by construction:
  * each customer gets a cutoff month c (random among valid cutoffs)
  * features use ONLY months c-obs+1 .. c (plus static attributes known at signup)
  * label churned = 1 iff the first churn decision falls in months c+1 .. c+H
  * customers who already churned at/before c are excluded (nothing left to predict)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ScenarioConfig
from src.simulator.lifecycle import SimResult

ID_COLS = ["customer_id", "cutoff_month", "cohort"]
LABEL = "churned"


def cutoff_bounds(cfg: ScenarioConfig, signup: np.ndarray, end1: np.ndarray):
    lo = signup + cfg.obs_window - 1
    hi = np.minimum(cfg.n_months - 1 - cfg.label_horizon,
                    np.where(end1 >= 0, end1 - 1, 10 ** 9))
    return lo, hi


def expected_label_rate(sim: SimResult, cfg: ScenarioConfig, signup: np.ndarray) -> float:
    """Expected share of positives in the ML table (deterministic; used for calibration)."""
    e = sim.churn1
    lo, hi = cutoff_bounds(cfg, signup, e)
    ncut = hi - lo + 1
    ok = ncut > 0
    if not ok.any():
        return 0.0
    pos_lo = np.maximum(lo, e - cfg.label_horizon)
    pos_hi = np.minimum(hi, e - 1)
    pos = np.where(e >= 0, np.maximum(0, pos_hi - pos_lo + 1), 0)
    return float((pos[ok] / ncut[ok]).mean())


def _win(arr: np.ndarray, rows: np.ndarray, cut: np.ndarray, obs: int) -> np.ndarray:
    idx = cut[:, None] - np.arange(obs)[None, :]      # col 0 = cutoff month, then older
    return arr[rows[:, None], idx].astype(float)


def build_flat_table(cfg: ScenarioConfig, customers: pd.DataFrame, lat: pd.DataFrame,
                     sim: SimResult, rng: np.random.Generator) -> pd.DataFrame:
    obs, H, T = cfg.obs_window, cfg.label_horizon, cfg.n_months
    signup = lat["signup_month"].to_numpy(int)
    term = lat["term"].to_numpy(int)
    e = sim.churn1
    lo, hi = cutoff_bounds(cfg, signup, e)
    rows = np.where(hi >= lo)[0]
    cut = lo[rows] + np.floor(rng.random(rows.size) * (hi[rows] - lo[rows] + 1)).astype(int)
    label = ((e[rows] >= 0) & (e[rows] <= cut + H)).astype(int)

    W = lambda a: _win(a, rows, cut, obs)
    deliv, skips, sched = W(sim.delivered), W(sim.skips), W(sim.scheduled)
    late, logins, mins, cust_ch = W(sim.late), W(sim.logins), W(sim.minutes), W(sim.custom)
    tk, tk_sent, tk_res, tk_neg = W(sim.tk_count), W(sim.tk_sent_sum), W(sim.tk_res_sum), W(sim.tk_neg)
    ref_c, ref_a, paused = W(sim.refund_cnt), W(sim.refund_amt), W(sim.paused)
    pay = W(sim.pay_status)
    fails_hist = np.cumsum(sim.pay_status >= 2, axis=1)[rows, cut]
    tk_hist = np.cumsum(sim.tk_count, axis=1)[rows, cut]

    tenure = cut - signup[rows] + 1
    r = (tenure) % term[rows]
    months_to_renewal = np.where(r == 0, term[rows], term[rows] - r)
    tk_sum = tk.sum(1)
    months = pd.period_range(cfg.start_date, periods=T, freq="M").to_timestamp()

    c = customers.iloc[rows]
    flat = pd.DataFrame({
        "customer_id": c["customer_id"].to_numpy(),
        "cutoff_month": months[cut],
        "cohort": months[signup[rows]].strftime("%Y-%m"),
        # static attributes
        "age": c["age"].to_numpy(), "gender": c["gender"].to_numpy(),
        "region": c["region"].to_numpy(),
        "acquisition_channel": c["acquisition_channel"].to_numpy(),
        "plan_type": c["plan_type"].to_numpy(), "price": c["price"].to_numpy(),
        "discount_used": c["discount_used"].astype(int).to_numpy(),
        "tenure_months": tenure, "months_to_renewal": months_to_renewal,
        # delivery / usage behaviour
        "units_delivered_win": deliv.sum(1), "skips_win": skips.sum(1),
        "skip_rate_win": skips.sum(1) / np.maximum(sched.sum(1), 1),
        "late_events_win": late.sum(1),
        "late_rate_win": late.sum(1) / np.maximum(deliv.sum(1), 1),
        "paused_months_win": paused.sum(1),
        # engagement
        "logins_win": logins.sum(1), "logins_last_month": logins[:, 0],
        "logins_trend": logins[:, 0] - logins[:, -1],
        "app_minutes_mean": mins.mean(1), "app_minutes_trend": mins[:, 0] - mins[:, -1],
        "customization_changes_win": cust_ch.sum(1),
        # payments
        "failed_payments_win": (pay >= 2).sum(1), "failed_payments_total": fails_hist,
        "refunds_win": ref_c.sum(1), "refund_amount_win": ref_a.sum(1),
        # support
        "tickets_win": tk_sum, "tickets_total": tk_hist,
        "neg_tickets_win": tk_neg.sum(1),
        "avg_sentiment_win": np.where(tk_sum > 0, tk_sent.sum(1) / np.maximum(tk_sum, 1), 0.15),  # 0.15 = typical when no ticket
        "avg_resolution_hours_win": tk_res.sum(1) / np.maximum(tk_sum, 1),
        LABEL: label,
    })
    return flat.reset_index(drop=True)
