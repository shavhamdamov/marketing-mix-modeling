"""Budget optimizer.

Given fitted per-channel response curves, allocate a fixed total budget to maximize predicted
outcome. Because each Hill response is concave over the operating range, the optimum equalizes
marginal returns across channels — spend flows out of saturated channels into under-saturated
ones. Solved with SciPy SLSQP.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from mmm.model import MMMFit


@dataclass
class Allocation:
    channels: list[str]
    current: dict[str, float]
    optimized: dict[str, float]
    predicted_current: float
    predicted_optimized: float

    @property
    def lift_pct(self) -> float:
        if self.predicted_current == 0:
            return 0.0
        return 100.0 * (self.predicted_optimized - self.predicted_current) / self.predicted_current

    def to_frame(self):
        import pandas as pd

        rows = []
        for c in self.channels:
            cur, opt = self.current[c], self.optimized[c]
            rows.append(
                {
                    "channel": c,
                    "current": cur,
                    "optimized": opt,
                    "delta": opt - cur,
                    "delta_pct": (100.0 * (opt - cur) / cur) if cur else np.nan,
                }
            )
        return pd.DataFrame(rows)


def _total_response(spend_vec: np.ndarray, fit: MMMFit) -> float:
    return float(sum(fit.fits[c].response(s) for c, s in zip(fit.channels, spend_vec)))


def optimize_budget(
    fit: MMMFit,
    current_spend: dict[str, float],
    total_budget: float | None = None,
    min_frac: float = 0.0,
    max_frac: float = 0.6,
) -> Allocation:
    """Allocate ``total_budget`` across channels to maximize predicted outcome.

    Parameters
    ----------
    current_spend : dict
        Current per-period spend per channel (the baseline to beat).
    total_budget : float, optional
        Budget to allocate. Defaults to the current total (pure reallocation).
    min_frac, max_frac : float
        Per-channel floor/cap as a fraction of the total budget, to keep solutions realistic
        (no channel gets 0% or 100%).
    """
    channels = fit.channels
    x0 = np.array([current_spend[c] for c in channels], dtype=float)
    budget = float(x0.sum()) if total_budget is None else float(total_budget)

    lower = min_frac * budget
    upper = max_frac * budget
    bounds = [(lower, upper) for _ in channels]
    constraints = [{"type": "eq", "fun": lambda s: np.sum(s) - budget}]

    # Start from a feasible proportional allocation.
    start = np.clip(x0 / x0.sum() * budget, lower, upper)
    start = start / start.sum() * budget

    result = minimize(
        lambda s: -_total_response(s, fit),
        start,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-9},
    )
    opt = np.clip(result.x, lower, upper)
    opt = opt / opt.sum() * budget  # renormalize to exactly hit budget

    return Allocation(
        channels=channels,
        current={c: float(v) for c, v in zip(channels, x0)},
        optimized={c: float(v) for c, v in zip(channels, opt)},
        predicted_current=fit.intercept + _total_response(x0, fit),
        predicted_optimized=fit.intercept + _total_response(opt, fit),
    )
