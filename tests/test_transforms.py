"""Property tests for adstock and saturation transforms."""

from __future__ import annotations

import numpy as np
import pytest

from mmm.transforms import geometric_adstock, hill_saturation, logistic_saturation


def test_adstock_preserves_mass_when_normalized():
    # Impulse early in a series longer than max_lag, so all carryover stays in-bounds.
    x = np.array([10.0] + [0.0] * 11)
    out = geometric_adstock(x, alpha=0.5, max_lag=8, normalize=True)
    # Normalized adstock spreads an impulse forward but conserves total mass.
    assert out.sum() == pytest.approx(x.sum(), rel=1e-6)


def test_adstock_carryover_direction():
    x = np.array([1.0, 0.0, 0.0, 0.0])
    out = geometric_adstock(x, alpha=0.6, normalize=False)
    # Effect decays monotonically into later periods.
    assert out[0] > out[1] > out[2] >= 0


def test_adstock_zero_alpha_is_identity():
    x = np.array([3.0, 1.0, 4.0, 1.0])
    out = geometric_adstock(x, alpha=0.0, normalize=True)
    np.testing.assert_allclose(out, x)


def test_adstock_rejects_bad_alpha():
    with pytest.raises(ValueError):
        geometric_adstock(np.array([1.0]), alpha=1.0)


def test_hill_is_monotonic_and_bounded():
    x = np.linspace(0, 100, 50)
    y = hill_saturation(x, kappa=10.0, slope=1.0)
    assert np.all(np.diff(y) >= 0)  # non-decreasing
    assert np.all((y >= 0) & (y < 1))


def test_hill_half_saturation_point():
    # At x == kappa, Hill response is exactly 0.5.
    assert hill_saturation(np.array([5.0]), kappa=5.0, slope=1.0)[0] == pytest.approx(0.5)


def test_logistic_saturation_bounds():
    y = logistic_saturation(np.array([0.0, 1.0, 10.0]), lam=0.5)
    assert y[0] == pytest.approx(0.0)
    assert np.all((y >= 0) & (y < 1))
