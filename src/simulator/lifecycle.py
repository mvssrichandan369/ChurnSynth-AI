"""Lifecycle simulation engine (vectorised over customers, loop over months).

Per month, for every in-force customer we:
  1. update latent state (engagement drifts, satisfaction reacts to bad experiences)
  2. emit observable behaviour (skips, late deliveries, logins, minutes, customisation)
  3. process billing (payment failure -> retry -> possible involuntary churn)
  4. emit support tickets (rate rises with late deliveries / payment failures)
  5. compute the churn hazard from drivers and draw the churn decision
     (decisions only happen at renewal points: monthly=every month, quarterly=every 3rd,
      annual=every 12th; hazard is compounded over the term)
  6. assign a lifecycle stage and (rarely) schedule a reactivation

Stages: 0 onboarding, 1 engaged, 2 at_risk, 3 churned, 4 reactivated.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import ScenarioConfig
from src.simulator import scenarios as sc
from src.simulator.hazard import sigmoid

STAGES = {0: "onboarding", 1: "engaged", 2: "at_risk", 3: "churned", 4: "reactivated"}
# Slot order is fixed (the engine works on slot indices); generator/tables.py maps each slot
# to a product-family-specific label (e.g. slot 1 = "late_deliveries" for boxes,
# "playback_quality" for streaming, "reliability_issues" for SaaS).
REASONS = ["price", "late_deliveries", "repeated_skips", "payment_failure",
           "poor_support", "low_engagement", "seasonal_other",
           "competitor_switch", "feature_removed"]
CATEGORIES = ["late_delivery", "billing", "quality_issue", "missing_item",
              "app_issue", "plan_change", "cancellation_request", "general_inquiry"]
_CAT_P = np.array([0.10, 0.10, 0.14, 0.10, 0.12, 0.12, 0.06, 0.26])
_CAT_RES = np.array([1.2, 0.8, 1.3, 1.2, 1.0, 0.6, 0.5, 0.7])   # resolution-time factor
_CAT_PEN = np.array([-0.30, -0.20, -0.30, -0.30, -0.10, 0.10, -0.40, 0.15])  # sentiment shift
_REFUND_CATS = (0, 2, 3)


@dataclass
class SimResult:
    n: int
    T: int
    in_force: np.ndarray
    paused: np.ndarray
    stage: np.ndarray
    scheduled: np.ndarray
    delivered: np.ndarray
    skips: np.ndarray
    late: np.ndarray
    logins: np.ndarray
    minutes: np.ndarray
    custom: np.ndarray
    pay_status: np.ndarray      # 0 none, 1 ok, 2 failed->recovered, 3 failed (final)
    bill_amt: np.ndarray
    tk_count: np.ndarray
    tk_sent_sum: np.ndarray
    tk_res_sum: np.ndarray
    tk_neg: np.ndarray
    refund_cnt: np.ndarray
    refund_amt: np.ndarray
    p_churn: np.ndarray
    spells: dict = field(default_factory=dict)
    tickets: dict = field(default_factory=dict)
    paused_at_end: np.ndarray | None = None

    @property
    def churn1(self) -> np.ndarray:
        return self.spells["end1"]


def simulate(cfg: ScenarioConfig, cust: pd.DataFrame, lat: pd.DataFrame, b0: float,
             rng: np.random.Generator) -> SimResult:
    n, T = len(cust), cfg.n_months
    s = lat["signup_month"].to_numpy(int)
    term = lat["term"].to_numpy(int)
    ps = lat["price_sens"].to_numpy(float)
    eng0 = lat["engagement"].to_numpy(float)
    sat_base = lat["sat_base"].to_numpy(float)
    pay_risk = lat["pay_risk"].to_numpy(float)
    bpm = lat["boxes_pm"].to_numpy(int)
    logist = lat["logistics"].to_numpy(float)
    monthly_eq = lat["monthly_equiv"].to_numpy(float)
    disc = cust["discount_used"].to_numpy(bool)
    affected = lat["affected"].to_numpy(bool) if "affected" in lat else np.zeros(n, bool)
    price_cycle = cust["price"].to_numpy(float)
    moy0 = pd.Timestamp(cfg.start_date).month - 1
    disc_frac, promo_m = sc.discount_params(cfg)
    shifts = sc.trait_shifts(cfg)
    noise_sd = 0.35 * shifts["noise_mult"]
    p_ref = float(sigmoid(b0))

    def Z(dt):
        return np.zeros((n, T), dtype=dt)

    in_force, paused_a = Z(bool), Z(np.int8)
    stage = np.full((n, T), -1, dtype=np.int8)
    scheduled, delivered, skips_a, late_a, logins_a, custom_a = (Z(np.int16) for _ in range(6))
    minutes_a = Z(np.float32)
    pay_status, bill_amt = Z(np.int8), Z(np.float32)
    tk_count, tk_neg, refund_cnt = Z(np.int16), Z(np.int16), Z(np.int16)
    tk_sent_sum, tk_res_sum, refund_amt, p_hist = (Z(np.float32) for _ in range(4))

    # state
    alive = np.zeros(n, bool)
    started_ever = np.zeros(n, bool)
    spell_start = np.zeros(n, int)
    eng = eng0.copy()
    sat = sat_base.copy()
    ema_late, ema_skip, ema_poor = (np.zeros(n) for _ in range(3))
    p_last = np.full(n, p_ref)
    pause_left = np.zeros(n, int)
    react_month = np.full(n, -1)
    react_until = np.full(n, -1)
    start1 = s.copy(); end1 = np.full(n, -1); reason1 = np.full(n, -1)
    start2 = np.full(n, -1); end2 = np.full(n, -1); reason2 = np.full(n, -1)
    tk_rows: list[dict] = []

    for m in range(T):
        new = s == m
        react = react_month == m
        alive |= new | react
        started_ever |= new
        spell_start[new | react] = m
        start2[react] = m
        react_until[react] = m + 3
        eng[new] = np.clip(eng0[new] + 0.15, 0, 1)
        eng[react] = eng0[react]
        sat[react] = 0.5 * (sat[react] + sat_base[react])
        for arr in (ema_late, ema_skip, ema_poor):
            arr[new | react] = 0.0

        k = m - spell_start
        is_paused = alive & (pause_left > 0)
        running = alive & ~is_paused
        in_force_m = running | is_paused
        in_force[:, m] = in_force_m
        paused_a[:, m] = is_paused
        moy = (moy0 + m) % 12
        season = cfg.seasonality_amp * np.cos(2 * np.pi * moy / 12)  # peaks in January

        # 1) latent engagement dynamics ------------------------------------
        target = (eng0 - 0.008 * k + 0.25 * (sat - 0.6) + 0.15 * np.exp(-k / 2.0)
                  + sc.engagement_boost(cfg, m))
        eng = np.where(running, np.clip(eng + 0.25 * (target - eng) + rng.normal(0, 0.04, n),
                                        0.02, 0.98), eng)

        # 2) observable behaviour -----------------------------------------
        skip_p = sigmoid(-2.2 + 3.5 * (0.5 - eng) + 1.5 * (0.6 - sat))
        skips = rng.binomial(bpm, skip_p) * running
        deliv = (bpm - skips) * running
        late_p = np.clip(0.04 + logist + sc.late_boost(cfg, m), 0, 0.9)
        late = rng.binomial(deliv, late_p)
        logins = rng.poisson(1 + 14 * eng ** 1.3) * running
        minutes = rng.gamma(2.0, (2 + 28 * eng) / 2.0) * (logins > 0) * running
        custom = rng.poisson(0.15 + 1.5 * eng * np.where(k < 2, 1.2, 1.0)) * running
        scheduled[:, m] = bpm * running
        delivered[:, m], skips_a[:, m], late_a[:, m] = deliv, skips, late
        logins_a[:, m], minutes_a[:, m], custom_a[:, m] = logins, minutes, custom
        late_frac = late / np.maximum(deliv, 1)
        skip_rate = skips / bpm

        # 3) billing -------------------------------------------------------
        billing = running & (k % term == 0)
        p_fail = np.clip(0.01 + 0.7 * pay_risk, 0, 0.6)
        fail1 = billing & (rng.random(n) < p_fail)
        retry_ok = (rng.random(n) < 0.65) | (k == 0)      # first charge must succeed
        final_fail = fail1 & ~retry_ok
        pay_status[:, m] = np.where(billing, np.where(~fail1, 1, np.where(retry_ok, 2, 3)), 0)
        promo_on = disc & (k < promo_m)
        bill_amt[:, m] = np.where(billing, price_cycle * sc.price_multiplier(cfg, m)
                                  * (1 - disc_frac * promo_on), 0)

        # 4) support tickets ----------------------------------------------
        lam = 0.04 + 0.6 * late_frac + 0.30 * fail1 + 0.10 * (1 - sat)
        n_tk = rng.poisson(np.where(running, lam, 0.0))
        tk_c = np.repeat(np.arange(n), n_tk)
        poor_cnt = np.zeros(n); refund_flag = np.zeros(n)
        if tk_c.size:
            sz = tk_c.size
            cat = rng.choice(len(CATEGORIES), size=sz, p=_CAT_P)
            u = rng.random((sz, 4))
            cat = np.where((late[tk_c] > 0) & (u[:, 0] < 0.6), 0, cat)
            cat = np.where(fail1[tk_c] & (u[:, 1] < 0.6), 1, cat)
            cat = np.where(u[:, 2] < np.clip(3 * p_last[tk_c], 0, 0.5), 6, cat)  # leading indicator
            res_h = np.exp(rng.normal(np.log(18 * sc.support_load(cfg, m) * _CAT_RES[cat]), 0.7))
            sent = np.clip(0.35 - 0.6 * np.minimum(res_h / 72, 2) + _CAT_PEN[cat]
                           + rng.normal(0, 0.25, sz), -1, 1)
            poor = (res_h > 48) | (sent < -0.3)
            refund = np.isin(cat, _REFUND_CATS) & (u[:, 3] < 0.35)
            ref_amt = np.where(refund, monthly_eq[tk_c] * rng.uniform(0.2, 1.0, sz), 0.0)
            poor_cnt = np.bincount(tk_c, weights=poor, minlength=n)
            tk_count[:, m] = np.bincount(tk_c, minlength=n)
            tk_sent_sum[:, m] = np.bincount(tk_c, weights=sent, minlength=n)
            tk_res_sum[:, m] = np.bincount(tk_c, weights=res_h, minlength=n)
            tk_neg[:, m] = np.bincount(tk_c, weights=(sent < -0.2), minlength=n)
            refund_cnt[:, m] = np.bincount(tk_c, weights=refund, minlength=n)
            refund_amt[:, m] = np.bincount(tk_c, weights=ref_amt, minlength=n)
            refund_flag = refund_cnt[:, m]
            tk_rows.append({"c": tk_c, "m": np.full(sz, m), "cat": cat, "sent": sent,
                            "res": res_h, "refund": ref_amt})

        # 5) satisfaction + EMAs --------------------------------------------
        sat = np.where(running, np.clip(sat + 0.10 * (sat_base - sat) - 0.35 * late_frac
                                        - 0.10 * fail1 - 0.10 * poor_cnt
                                        + 0.03 * (refund_flag > 0)
                                        - sc.sat_shock(cfg, m, affected), 0, 1), sat)
        ema_late = np.where(running, 0.5 * ema_late + 0.5 * late_frac, ema_late)
        ema_skip = np.where(running, 0.5 * ema_skip + 0.5 * skip_rate, ema_skip)
        ema_poor = np.where(running, 0.5 * ema_poor + 0.5 * np.minimum(poor_cnt, 2) / 2, ema_poor)

        # 6) churn hazard ----------------------------------------------------
        price_level = np.log(monthly_eq * sc.price_multiplier(cfg, m) / cfg.base_price)
        promo_exp = disc & (k >= promo_m) & (k < promo_m + 2)
        pressure = (price_level + 4.0 * sc.hike_fraction(cfg, m)
                    + 0.8 * promo_exp * (disc_frac / 0.30))
        c_price = 2.5 * ps * pressure + 1.5 * (ps - 0.4)
        c_late, c_skip, c_sup = 5.0 * ema_late, 3.0 * ema_skip, 3.0 * ema_poor
        c_eng, c_sat = 3.0 * (0.5 - eng), 2.0 * (0.65 - sat)
        logit = (b0 + c_price + c_late + c_skip + c_sup + c_eng + c_sat + season
                 + sc.launch_bump(cfg, k) + sc.event_logit(cfg, m, k, ps, disc, affected)
                 + rng.normal(0, noise_sd, n))
        p = sigmoid(logit)
        p_hist[:, m] = p
        renew_pt = ((k + 1) % term) == 0
        p_term = np.where(term == 1, p, 1 - (1 - p) ** term)
        vol = running & renew_pt & (rng.random(n) < p_term)
        invol = running & final_fail & (k >= 1)
        churn = vol | invol

        if churn.any():
            comp_t, feat_t = sc.reason_terms(cfg, m, ps, affected)
            terms = np.stack([c_price - 1.5 * (ps - 0.4), 5.0 * (ema_late - 0.05),
                              3.0 * (ema_skip - 0.08), np.zeros(n), c_sup,
                              np.maximum(c_eng, 0), np.maximum(season, 0) + 0 * ps,
                              comp_t, feat_t], axis=1)
            why = terms.argmax(axis=1)
            why = np.where(terms.max(axis=1) < 0.2, 6, why)
            why = np.where(invol, 3, why)
            first = churn & (end1 == -1)
            second = churn & (end1 != -1)
            end1[first], reason1[first] = m, why[first]
            end2[second], reason2[second] = m, why[second]
            p_react = np.clip(0.10 + 0.25 * (sat - 0.5), 0.02, 0.3) * np.where(invol, 1.5, 1.0)
            do_react = first & (rng.random(n) < p_react)
            rm = m + rng.integers(2, 7, n)
            ok = do_react & (rm < T)
            react_month[ok] = rm[ok]
            alive[churn] = False

        # pauses (heavy skippers sometimes pause instead of cancelling)
        pausers = running & ~churn & (skip_rate >= 0.75) & (rng.random(n) < 0.35)
        pause_left[is_paused] -= 1
        pause_left[pausers] = rng.integers(1, 3, pausers.sum())

        # stage assignment ---------------------------------------------------
        st = np.full(n, -1, dtype=np.int8)
        st[started_ever & ~in_force_m] = 3
        run_st = np.where(p > 2.5 * p_ref, 2, 1)
        run_st = np.where(k < 2, 0, run_st)
        run_st = np.where(m < react_until, 4, run_st)
        st[running] = run_st[running]
        st[is_paused] = 2
        stage[:, m] = st
        p_last = np.where(running, p, p_last)

    # collect tickets
    if tk_rows:
        tickets = {key: np.concatenate([r[key] for r in tk_rows]) for key in tk_rows[0]}
    else:
        tickets = {key: np.array([]) for key in ("c", "m", "cat", "sent", "res", "refund")}
    return SimResult(
        n=n, T=T, in_force=in_force, paused=paused_a, stage=stage, scheduled=scheduled,
        delivered=delivered, skips=skips_a, late=late_a, logins=logins_a, minutes=minutes_a,
        custom=custom_a, pay_status=pay_status, bill_amt=bill_amt, tk_count=tk_count,
        tk_sent_sum=tk_sent_sum, tk_res_sum=tk_res_sum, tk_neg=tk_neg,
        refund_cnt=refund_cnt, refund_amt=refund_amt, p_churn=p_hist,
        spells={"start1": start1, "end1": end1, "reason1": reason1, "start2": start2,
                "end2": end2, "reason2": reason2, "react_month": react_month},
        tickets=tickets, paused_at_end=(pause_left > 0) & alive)
