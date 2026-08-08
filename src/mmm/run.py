"""End-to-end MMM pipeline: load data -> fit -> report contributions -> optimize budget -> plots.

Usage:
    python -m mmm.run --backend nnls
    python -m mmm.run --backend bayesian --weeks 104
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mmm.data import load_dataset
from mmm.model import fit_bayesian, fit_nnls
from mmm.optimize import optimize_budget
from mmm.plots import plot_allocation, plot_contributions, plot_response_curves


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the marketing mix model end-to-end.")
    parser.add_argument("--backend", choices=["nnls", "bayesian"], default="nnls")
    parser.add_argument("--source", choices=["synthetic", "warehouse", "auto"], default="synthetic")
    parser.add_argument("--weeks", type=int, default=104, help="Synthetic history length.")
    parser.add_argument("--outdir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data (backend={args.backend}, source={args.source}) ...")
    data = load_dataset(weeks=args.weeks, source=args.source)
    print(f"  source: {data.source}  |  weeks: {len(data.target)}  |  channels: {len(data.channels)}")

    print("Fitting model ...")
    fit = fit_bayesian(data) if args.backend == "bayesian" else fit_nnls(data)
    print(f"  backend: {fit.backend}  |  diagnostics: {_fmt_diag(fit.diagnostics)}")

    print("\nEstimated channel effects (beta, adstock alpha, half-sat kappa):")
    for c in fit.channels:
        f = fit.fits[c]
        print(f"  {c:<14} beta={f.beta:8.1f}   alpha={f.alpha:.2f}   kappa={f.kappa:.2f}")

    # Optimize on the most recent period's spend as the "current" plan.
    current = {c: float(data.spend[c].iloc[-8:].mean()) for c in data.channels}
    alloc = optimize_budget(fit, current)

    print("\nBudget reallocation (same total spend):")
    print(alloc.to_frame().to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print(f"\n  Predicted outcome:  {alloc.predicted_current:,.1f} -> "
          f"{alloc.predicted_optimized:,.1f}   ({alloc.lift_pct:+.1f}%)")

    max_spend = {c: float(data.spend[c].max()) for c in data.channels}
    plot_response_curves(fit, max_spend, args.outdir / "response_curves.png")
    plot_contributions(fit, data.spend, args.outdir / "contributions.png")
    plot_allocation(alloc, args.outdir / "allocation.png")
    print(f"\nSaved plots to {args.outdir}/")

    if data.source == "synthetic" and data.ground_truth:
        _report_recovery(data, fit)


def _fmt_diag(d: dict) -> str:
    return ", ".join(f"{k}={v:.3f}" for k, v in d.items() if isinstance(v, (int, float)))


def _report_recovery(data, fit) -> None:
    """On synthetic data, show that estimated channel rank matches the ground truth."""
    truth = data.ground_truth["params"]
    true_rank = sorted(data.channels, key=lambda c: truth[c]["beta"], reverse=True)
    est_rank = sorted(data.channels, key=lambda c: fit.fits[c].beta, reverse=True)
    spearman = np.corrcoef(
        [true_rank.index(c) for c in data.channels],
        [est_rank.index(c) for c in data.channels],
    )[0, 1]
    print("\nGround-truth check (synthetic):")
    print(f"  true effect order: {' > '.join(true_rank)}")
    print(f"  est. effect order: {' > '.join(est_rank)}")
    print(f"  rank correlation:  {spearman:.2f}")


if __name__ == "__main__":
    main()
