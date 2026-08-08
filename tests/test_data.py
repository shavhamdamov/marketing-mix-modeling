"""Tests for the data layer (synthetic generator integrity)."""

from __future__ import annotations

from mmm.data import CHANNELS, make_synthetic


def test_synthetic_shape_and_channels():
    data = make_synthetic(weeks=80, seed=1)
    assert list(data.spend.columns) == CHANNELS
    assert len(data.spend) == 80
    assert len(data.target) == 80


def test_synthetic_is_deterministic():
    a = make_synthetic(weeks=52, seed=5)
    b = make_synthetic(weeks=52, seed=5)
    assert a.spend.equals(b.spend)
    assert a.target.equals(b.target)


def test_synthetic_has_ground_truth():
    data = make_synthetic(weeks=52, seed=5)
    assert "params" in data.ground_truth
    assert set(data.ground_truth["params"]) == set(CHANNELS)


def test_spend_and_target_non_negative():
    data = make_synthetic(weeks=52, seed=2)
    assert (data.spend.to_numpy() >= 0).all()
    assert (data.target.to_numpy() >= 0).all()
