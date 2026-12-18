"""Relational table builders (customers, subscriptions, monthly_activity, payments, tickets)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ScenarioConfig
from src.llm.text_gen import TextGenerator
from src.llm import templates as TPL
from src.simulator.lifecycle import REASONS, STAGES, SimResult


def _months(cfg: ScenarioConfig) -> pd.DatetimeIndex:
    return pd.period_range(cfg.start_date, periods=cfg.n_months, freq="M").to_timestamp()


def _sent_label(score: np.ndarray) -> np.ndarray:
    return np.where(score < -0.2, "negative", np.where(score > 0.25, "positive", "neutral"))


def build_tables(cfg: ScenarioConfig, customers: pd.DataFrame, lat: pd.DataFrame,
                 sim: SimResult, text: TextGenerator, rng: np.random.Generator) -> dict:
    n, T = sim.n, sim.T
    months = _months(cfg)
    ids = customers["customer_id"].to_numpy()
    sp = sim.spells
    day = lat["billing_day"].to_numpy(int)
    fam = cfg.family
    reason_labels = TPL.REASON_LABELS[fam]
    assert len(reason_labels) == len(REASONS)

    # ---------------- subscriptions (one row per spell) ----------------------
    def spell_rows(idx, start, end, reason, spell_no, sub_ids):
        has_end = end[idx] >= 0
        status = np.where(has_end, "churned", np.where(sim.paused_at_end[idx], "paused", "active"))
        end_date = pd.Series(pd.NaT, index=range(len(idx)), dtype="datetime64[ns]")
        end_date[has_end] = (months[end[idx][has_end]] + pd.offsets.MonthEnd(0)).to_numpy()
        reasons = np.where(has_end, np.array(reason_labels + [""])[reason[idx]], "")
        feedback = [text.cancellation_feedback(r, rng) if r else "" for r in reasons]
        return pd.DataFrame({
            "subscription_id": sub_ids, "customer_id": ids[idx], "spell": spell_no,
            "start_date": months[start[idx]] + pd.to_timedelta(day[idx] - 1, unit="D")
            if spell_no == 1 else months[start[idx]],
            "end_date": end_date.to_numpy(), "status": status,
            "churn_reason": np.where(reasons == "", None, reasons),
            "cancellation_feedback": feedback})

    idx1 = np.arange(n)
    sub1_ids = np.array([f"S{i + 1:06d}" for i in idx1])
    subs = [spell_rows(idx1, sp["start1"], sp["end1"], sp["reason1"], 1, sub1_ids)]
    idx2 = np.where(sp["start2"] >= 0)[0]
    sub2_ids = np.array([f"S{n + j + 1:06d}" for j in range(len(idx2))])
    if len(idx2):
        subs.append(spell_rows(idx2, sp["start2"], sp["end2"], sp["reason2"], 2, sub2_ids))
    subscriptions = pd.concat(subs, ignore_index=True)

    sub2_map = dict(zip(idx2, sub2_ids))   # customer index -> spell-2 subscription id
    def sub_id(ci, mi):
        r2 = sp["start2"][ci]
        return np.where((r2 >= 0) & (mi >= r2), [sub2_map.get(c, "") for c in ci], sub1_ids[ci])

    # ---------------- monthly activity --------------------------------------
    ci, mi = np.nonzero(sim.in_force)
    monthly = pd.DataFrame({
        "customer_id": ids[ci], "month": months[mi], "month_index": mi,
        "lifecycle_stage": np.array([STAGES.get(int(x), "") for x in sim.stage[ci, mi]]),
        "units_delivered": sim.delivered[ci, mi], "skips": sim.skips[ci, mi],
        "late_events": sim.late[ci, mi], "logins": sim.logins[ci, mi],
        "app_usage_minutes": sim.minutes[ci, mi].round(1),
        "customization_changes": sim.custom[ci, mi], "is_paused": sim.paused[ci, mi]})

    # ---------------- tickets -------------------------------------------------
    tk = sim.tickets
    tc, tm = tk["c"].astype(int), tk["m"].astype(int)
    tday = rng.integers(0, 27, len(tc))
    if len(tc):  # a ticket cannot predate the customer's signup day
        tday = np.where(tm == lat['signup_month'].to_numpy(int)[tc], np.maximum(tday, day[tc] - 1), tday)
    sent = tk["sent"]
    labels = _sent_label(sent)
    cats = np.array(TPL.CATEGORY_SLOTS[fam])[tk["cat"].astype(int)] if len(tc) else np.array([])
    messages = [text.ticket_message(c, s, rng) for c, s in zip(cats, labels)]
    tickets = pd.DataFrame({
        "customer_id": ids[tc], "subscription_id": sub_id(tc, tm) if len(tc) else [],
        "created_date": months[tm] + pd.to_timedelta(tday, unit="D") if len(tc) else pd.NaT,
        "category": cats, "sentiment_score": sent.round(3), "sentiment": labels,
        "resolution_time_hours": tk["res"].round(1), "message": messages,
        "refund_issued": tk["refund"] > 0}).sort_values("created_date").reset_index(drop=True)
    tickets.insert(0, "ticket_id", [f"T{i + 1:07d}" for i in range(len(tickets))])

    # ---------------- payments (charges, retries, refunds) -----------------------
    ci, mi = np.nonzero(sim.pay_status)
    st = sim.pay_status[ci, mi]
    base_date = months[mi] + pd.to_timedelta(np.minimum(day[ci], 28) - 1, unit="D")
    amt = sim.bill_amt[ci, mi].round(2)
    sid = sub_id(ci, mi)
    pay = [pd.DataFrame({"customer_id": ids[ci], "subscription_id": sid, "payment_date": base_date,
                         "amount": amt, "currency": cfg.currency, "payment_type": "charge",
                         "status": np.where(st == 1, "success", "failed"), "attempt": 1})]
    ret = st >= 2
    pay.append(pd.DataFrame({"customer_id": ids[ci][ret], "subscription_id": sid[ret],
                             "payment_date": base_date[ret] + pd.Timedelta(days=3), "amount": amt[ret],
                             "currency": cfg.currency, "payment_type": "charge", "status": np.where(st[ret] == 2, "success", "failed"),
                             "attempt": 2}))
    rf = tk["refund"] > 0 if len(tc) else np.array([], bool)
    if rf.any():
        pay.append(pd.DataFrame({"customer_id": ids[tc][rf], "subscription_id": sub_id(tc, tm)[rf],
                                 "payment_date": months[tm][rf] + pd.to_timedelta(tday[rf] + 2, unit="D"),
                                 "amount": tk["refund"][rf].round(2), "currency": cfg.currency,
                                 "payment_type": "refund",
                                 "status": "success", "attempt": 1}))
    payments = pd.concat(pay, ignore_index=True).sort_values("payment_date").reset_index(drop=True)
    payments.insert(0, "payment_id", [f"P{i + 1:07d}" for i in range(len(payments))])

    cust_public = customers.copy()
    return {"customers": cust_public, "subscriptions": subscriptions, "monthly_activity": monthly,
            "support_tickets": tickets, "payments": payments}
