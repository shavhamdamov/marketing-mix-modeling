"""Media transforms: geometric adstock (carryover) and saturation (diminishing returns).

Pure NumPy so they are fast, differentiable-friendly, and dependency-light. These are the two
mechanics that separate an MMM from a naive spend regression.
"""

from __future__ import annotations

import numpy as np


def geometric_adstock(
    x: np.ndarray, alpha: float, max_lag: int = 8, normalize: bool = True
) -> np.ndarray:
    """Apply geometric adstock (carryover) to a 1-D spend series.

    ``adstock(x)[t] = sum_{l=0}^{L-1} alpha**l * x[t-l]``, optionally normalized by the sum of
    weights so the transform preserves the scale of ``x`` (keeping coefficients interpretable).

    Parameters
    ----------
    x : array-like
        Spend series (chronological order).
    alpha : float
        Retention rate in ``[0, 1)``. Higher = longer carryover.
    max_lag : int
        Number of lags to accumulate.
    normalize : bool
        Divide by ``sum(alpha**l)`` so total mass is preserved.
    """
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be in [0, 1)")
    x = np.asarray(x, dtype=float)
    weights = alpha ** np.arange(max_lag)
    out = np.zeros_like(x)
    for lag, w in enumerate(weights):
        if lag == 0:
            out += w * x
        else:
            out[lag:] += w * x[:-lag]
    if normalize:
        out /= weights.sum()
    return out


def hill_saturation(x: np.ndarray, kappa: float, slope: float = 1.0) -> np.ndarray:
    """Hill saturation curve, mapping spend to a diminishing-returns response in ``[0, 1)``.

    ``hill(x) = x**s / (kappa**s + x**s)``. ``kappa`` is the half-saturation point (the spend at
    which response reaches 0.5); ``slope`` controls how sharply the curve bends.
    """
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    x = np.asarray(x, dtype=float)
    x = np.clip(x, 0, None)
    xs = np.power(x, slope)
    return xs / (np.power(kappa, slope) + xs)


def logistic_saturation(x: np.ndarray, lam: float) -> np.ndarray:
    """Logistic saturation: ``1 - exp(-lam * x)``, an alternative concave response in ``[0, 1)``."""
    if lam <= 0:
        raise ValueError("lam must be positive")
    x = np.asarray(x, dtype=float)
    return 1.0 - np.exp(-lam * np.clip(x, 0, None))
