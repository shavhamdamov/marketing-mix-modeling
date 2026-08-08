"""MMM estimators.

Two backends share one response parameterization (adstock -> Hill saturation -> linear effect):

* ``fit_nnls``  — fast, deterministic non-negative least squares over transformed channels.
                  Great for CI and quick iteration; no heavy dependencies.
* ``fit_bayesian`` — full PyMC posterior with priors on adstock, saturation, and channel
                     effects, yielding credible intervals. This is the headline method; PyMC is
                     imported lazily so the fast path never pays for it.

Both return a :class:`MMMFit` exposing per-channel response curves the optimizer consumes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from mmm.data import MMMDataset
from mmm.transforms import geometric_adstock, hill_saturation


@dataclass
class ChannelFit:
    channel: str
    alpha: float
    kappa: float
    slope: float
    beta: float

    def response(self, spend: float | np.ndarray) -> float | np.ndarray:
        """Steady-state response for a given per-period spend level."""
        return self.beta * hill_saturation(np.asarray(spend, dtype=float), self.kappa, self.slope)


@dataclass
class MMMFit:
    channels: list[str]
    intercept: float
    fits: dict[str, ChannelFit]
    backend: str
    diagnostics: dict

    def contributions(self, spend_matrix) -> dict[str, np.ndarray]:
        out = {}
        for c in self.channels:
            f = self.fits[c]
            adstocked = geometric_adstock(np.asarray(spend_matrix[c], dtype=float), f.alpha)
            out[c] = f.response(adstocked)
        return out


def _design(data: MMMDataset, alpha: float, kappas: dict[str, float]) -> np.ndarray:
    """Build [intercept | saturated-adstocked channels] design matrix for a shared alpha."""
    cols = [np.ones(len(data.target))]
    for c in data.channels:
        x = data.spend[c].to_numpy()
        cols.append(hill_saturation(geometric_adstock(x, alpha), kappas[c]))
    return np.column_stack(cols)


def fit_nnls(data: MMMDataset) -> MMMFit:
    """Fast estimator: grid-search a shared adstock alpha, solve effects (and baseline) via NNLS.

    The intercept is fit *inside* the NNLS as a non-negative baseline column, and non-negative
    least squares enforces the domain constraint that channel effects are >= 0 — mirroring the
    Bayesian prior while staying fully deterministic. Alpha is chosen by best in-sample fit.
    """
    y = data.target.to_numpy()
    channels = data.channels
    kappas = {
        c: max(float(np.median(data.spend[c][data.spend[c] > 0])) if (data.spend[c] > 0).any() else 1.0, 1e-3)
        for c in channels
    }

    best = {"r2": -np.inf}
    for alpha in np.linspace(0.0, 0.9, 10):
        X = _design(data, alpha, kappas)
        coef, resid = nnls(X, y)
        yhat = X @ coef
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        if r2 > best["r2"]:
            best = {"r2": r2, "alpha": float(alpha), "coef": coef, "resid": float(resid)}

    coef = best["coef"]
    intercept, betas = float(coef[0]), coef[1:]
    fits = {
        c: ChannelFit(channel=c, alpha=best["alpha"], kappa=kappas[c], slope=1.0, beta=float(b))
        for c, b in zip(channels, betas)
    }
    return MMMFit(
        channels=channels,
        intercept=intercept,
        fits=fits,
        backend="nnls",
        diagnostics={"r_squared": best["r2"], "adstock_alpha": best["alpha"], "residual_norm": best["resid"]},
    )


def fit_bayesian(
    data: MMMDataset, draws: int = 1000, tune: int = 1000, chains: int = 2, seed: int = 0
) -> MMMFit:
    """Full Bayesian MMM via PyMC. Returns posterior-mean response curves + diagnostics.

    Requires the optional ``bayesian`` extra (``pip install -e ".[bayesian]"``).
    """
    try:
        import arviz as az
        import pymc as pm
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "The Bayesian backend needs PyMC/ArviZ. Install with: pip install -e '.[bayesian]'"
        ) from exc

    y = data.target.to_numpy()
    channels = data.channels
    spend = {c: data.spend[c].to_numpy() for c in channels}
    kappa_scale = {c: max(np.median(spend[c][spend[c] > 0]) if np.any(spend[c] > 0) else 1.0, 1e-3)
                   for c in channels}

    with pm.Model():
        intercept = pm.Normal("intercept", mu=y.mean(), sigma=y.std())
        mu = intercept
        for c in channels:
            alpha = pm.Beta(f"alpha_{c}", alpha=3.0, beta=3.0)
            kappa = pm.HalfNormal(f"kappa_{c}", sigma=kappa_scale[c])
            beta = pm.HalfNormal(f"beta_{c}", sigma=y.std())

            # Geometric adstock as a pytensor cumulative expression.
            import pytensor.tensor as pt

            weights = alpha ** pt.arange(8)
            weights = weights / pt.sum(weights)
            x = spend[c]
            adstocked = sum(
                weights[lag]
                * pt.concatenate([pt.zeros(lag), pt.as_tensor_variable(x[: len(x) - lag])])
                for lag in range(8)
            )
            sat = adstocked / (kappa + adstocked)  # slope fixed to 1 for stability
            mu = mu + beta * sat

        sigma = pm.HalfNormal("sigma", sigma=y.std())
        pm.Normal("y", mu=mu, sigma=sigma, observed=y)
        idata = pm.sample(
            draws=draws, tune=tune, chains=chains, random_seed=seed, progressbar=False
        )

    post = idata.posterior
    intercept_hat = float(post["intercept"].mean())
    fits = {}
    for c in channels:
        fits[c] = ChannelFit(
            channel=c,
            alpha=float(post[f"alpha_{c}"].mean()),
            kappa=float(post[f"kappa_{c}"].mean()),
            slope=1.0,
            beta=float(post[f"beta_{c}"].mean()),
        )
    summary = az.summary(idata, var_names=["intercept", "sigma"])
    full_summary = az.summary(idata)  # includes an r_hat column across all params
    rhat_max = float(full_summary["r_hat"].max()) if "r_hat" in full_summary else float("nan")
    return MMMFit(
        channels=channels,
        intercept=intercept_hat,
        fits=fits,
        backend="bayesian",
        diagnostics={"rhat_max": rhat_max, "summary": summary},
    )
