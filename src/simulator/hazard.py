"""Hazard-model helpers: sigmoid and intercept calibration.

The monthly churn probability is a logistic hazard
    P(churn_t) = sigmoid(b0 + sum_i w_i * driver_i,t)
`b0` is found by bisection so the *dataset-level* churn rate hits the user's target.
Because the simulation uses common random numbers (same seed each call), the
objective is deterministic and monotone in b0, which makes bisection reliable.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def calibrate_intercept(objective: Callable[[float], float], target: float,
                        lo: float = -9.0, hi: float = 3.0, tol: float = 0.004,
                        max_iter: int = 16) -> tuple[float, float, list]:
    """Find b0 such that objective(b0) ~= target (objective increasing in b0)."""
    history: list[tuple[float, float]] = []
    best_b, best_val = lo, objective(lo)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        val = objective(mid)
        history.append((mid, val))
        if abs(val - target) < abs(best_val - target):
            best_b, best_val = mid, val
        if abs(val - target) <= tol:
            break
        if val < target:
            lo = mid
        else:
            hi = mid
    return best_b, best_val, history
