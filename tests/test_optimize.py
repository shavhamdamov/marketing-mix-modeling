"""Tests for the budget optimizer and the fast NNLS estimator."""

from __future__ import annotations

import numpy as np

from mmm.data import make_synthetic
from mmm.model import ChannelFit, MMMFit, fit_nnls
from mmm.optimize import optimize_budget


def _toy_fit() -> MMMFit:
    # Two channels: 'good' has higher effect and later saturation than 'bad'.
    fits = {
        "good": ChannelFit("good", alpha=0.5, kappa=5.0, slope=1.0, beta=100.0),
        "bad": ChannelFit("bad", alpha=0.5, kappa=1.0, slope=1.0, beta=20.0),
    }
    return MMMFit(channels=["good", "bad"], intercept=10.0, fits=fits, backend="test", diagnostics={})


def test_optimizer_respects_budget():
    fit = _toy_fit()
    current = {"good": 3.0, "bad": 3.0}
    alloc = optimize_budget(fit, current, max_frac=1.0)
    np.testing.assert_allclose(sum(alloc.optimized.values()), 6.0, rtol=1e-6)


def test_optimizer_shifts_toward_higher_roi_channel():
    fit = _toy_fit()
    current = {"good": 3.0, "bad": 3.0}
    alloc = optimize_budget(fit, current, max_frac=1.0)
    # The higher-effect, later-saturating channel should receive more budget.
    assert alloc.optimized["good"] > alloc.optimized["bad"]


def test_optimizer_never_decreases_predicted_outcome():
    fit = _toy_fit()
    current = {"good": 1.0, "bad": 5.0}  # deliberately misallocated
    alloc = optimize_budget(fit, current, max_frac=1.0)
    assert alloc.predicted_optimized >= alloc.predicted_current - 1e-6
    assert alloc.lift_pct >= -1e-6


def test_nnls_recovers_nonnegative_effects_and_rank():
    data = make_synthetic(weeks=104, seed=3)
    fit = fit_nnls(data)
    # All effects non-negative.
    assert all(fit.fits[c].beta >= 0 for c in fit.channels)
    # Reasonable in-sample fit on well-specified synthetic data.
    assert fit.diagnostics["r_squared"] > 0.5
    # Top true channel should land in the top half of estimated effects.
    truth = data.ground_truth["params"]
    top_true = max(fit.channels, key=lambda c: truth[c]["beta"])
    est_rank = sorted(fit.channels, key=lambda c: fit.fits[c].beta, reverse=True)
    assert est_rank.index(top_true) < len(fit.channels) // 2 + 1
