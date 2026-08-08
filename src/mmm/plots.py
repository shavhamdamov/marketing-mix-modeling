"""Plotting: response curves, channel contributions, and the optimized allocation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / CI-safe
import matplotlib.pyplot as plt
import numpy as np

from mmm.model import MMMFit
from mmm.optimize import Allocation


def plot_response_curves(fit: MMMFit, max_spend: dict[str, float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in fit.channels:
        grid = np.linspace(0, max_spend[c] * 1.5, 100)
        ax.plot(grid, fit.fits[c].response(grid), label=c)
    ax.set_xlabel("Per-period spend")
    ax.set_ylabel("Incremental outcome")
    ax.set_title("Channel response curves (diminishing returns)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_allocation(alloc: Allocation, path: Path) -> None:
    df = alloc.to_frame()
    x = np.arange(len(df))
    width = 0.4
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, df["current"], width, label="current")
    ax.bar(x + width / 2, df["optimized"], width, label="optimized")
    ax.set_xticks(x)
    ax.set_xticklabels(df["channel"].tolist(), rotation=30, ha="right")
    ax.set_ylabel("Spend")
    ax.set_title(f"Optimized budget allocation  (+{alloc.lift_pct:.1f}% predicted outcome)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_contributions(fit: MMMFit, spend_matrix, path: Path) -> None:
    contribs = fit.contributions(spend_matrix)
    totals = {c: float(np.sum(v)) for c, v in contribs.items()}
    names = list(totals.keys())
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x, list(totals.values()))
    ax.set_ylabel("Total incremental outcome")
    ax.set_title("Estimated channel contributions")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
