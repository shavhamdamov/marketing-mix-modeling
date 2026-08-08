"""Data loading for the MMM.

Two sources, in priority order:
1. The ``mart_channel_performance`` table from the companion ``modern-data-stack-analytics``
   DuckDB warehouse, if it exists — this is the "system" path linking the two projects.
2. A self-contained synthetic generator with *known ground-truth* parameters, so the repo runs
   stand-alone and its estimator can be validated against the truth it was asked to recover.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from mmm.transforms import geometric_adstock, hill_saturation

CHANNELS = ["paid_search", "paid_social", "display", "content", "events", "email"]

# Candidate locations for the companion warehouse (relative to this repo).
WAREHOUSE_CANDIDATES = [
    Path(__file__).resolve().parents[2] / "modern-data-stack-analytics" / "dbt" / "warehouse.duckdb",
    Path(__file__).resolve().parents[3] / "modern-data-stack-analytics" / "dbt" / "warehouse.duckdb",
]


@dataclass
class MMMDataset:
    """Container for a modeling frame plus optional ground truth (synthetic only)."""

    spend: pd.DataFrame  # weeks x channels
    target: pd.Series  # weekly outcome (e.g. new accounts)
    channels: list[str]
    source: str
    ground_truth: dict = field(default_factory=dict)


def _find_warehouse() -> Path | None:
    for p in WAREHOUSE_CANDIDATES:
        if p.exists():
            return p
    return None


def load_from_warehouse(path: Path) -> MMMDataset:
    """Aggregate the daily mart to a weekly channel spend matrix + weekly acquisitions target."""
    import duckdb

    con = duckdb.connect(str(path), read_only=True)
    df = con.execute(
        """
        select
            date_trunc('week', spend_date) as week,
            channel,
            sum(spend) as spend,
            sum(new_accounts) as new_accounts
        from main_marts.mart_channel_performance
        group by 1, 2
        order by 1, 2
        """
    ).fetchdf()
    con.close()

    spend = df.pivot_table(index="week", columns="channel", values="spend", fill_value=0.0)
    channels = [c for c in CHANNELS if c in spend.columns]
    spend = spend[channels]
    target = (
        df.groupby("week")["new_accounts"].sum().reindex(spend.index).fillna(0.0).rename("target")
    )
    return MMMDataset(spend=spend, target=target, channels=channels, source=f"warehouse:{path.name}")


def make_synthetic(weeks: int = 104, seed: int = 7) -> MMMDataset:
    """Generate weekly spend + outcome from known adstock/saturation/effect parameters."""
    rng = np.random.default_rng(seed)
    channels = CHANNELS

    # Ground-truth parameters per channel.
    truth = {
        "paid_search": dict(alpha=0.6, kappa=1.2, slope=1.0, beta=140.0, base_spend=1.8),
        "paid_social": dict(alpha=0.5, kappa=1.0, slope=1.0, beta=90.0, base_spend=1.2),
        "display": dict(alpha=0.7, kappa=0.6, slope=1.0, beta=45.0, base_spend=0.9),
        "content": dict(alpha=0.8, kappa=0.8, slope=1.0, beta=60.0, base_spend=0.4),
        "events": dict(alpha=0.4, kappa=1.5, slope=1.0, beta=110.0, base_spend=0.9),
        "email": dict(alpha=0.3, kappa=0.3, slope=1.0, beta=25.0, base_spend=0.15),
    }

    idx = pd.date_range("2024-01-01", periods=weeks, freq="W")
    spend = pd.DataFrame(index=idx, columns=channels, dtype=float)
    for c in channels:
        season = 1.0 + 0.25 * np.sin(2 * np.pi * np.arange(weeks) / 52)
        noise = rng.uniform(0.7, 1.3, weeks)
        spend[c] = np.clip(truth[c]["base_spend"] * season * noise, 0.01, None)

    baseline = 300.0
    outcome = np.full(weeks, baseline)
    contributions = {}
    for c in channels:
        p = truth[c]
        adstocked = geometric_adstock(spend[c].to_numpy(), p["alpha"])
        response = p["beta"] * hill_saturation(adstocked, p["kappa"], p["slope"])
        contributions[c] = response
        outcome += response
    outcome += rng.normal(0, 15, weeks)  # observation noise

    target = pd.Series(np.clip(outcome, 0, None), index=idx, name="target")
    return MMMDataset(
        spend=spend,
        target=target,
        channels=channels,
        source="synthetic",
        ground_truth={"params": truth, "baseline": baseline, "contributions": contributions},
    )


def load_dataset(weeks: int = 104, source: str = "synthetic") -> MMMDataset:
    """Load modeling data.

    source:
        "synthetic" (default) — ground-truth generator; use this to see the method recover known
                    effects. This is what the demo and CI run.
        "warehouse" — the companion project's ``mart_channel_performance``. Wired end-to-end: that
                    project drives acquisitions from adstocked, saturated spend, so this path
                    recovers real channel effects on realistically noisy weekly operational data.
        "auto" — warehouse if present, else synthetic.
    """
    if source in ("warehouse", "auto"):
        wh = _find_warehouse()
        if wh is not None:
            try:
                return load_from_warehouse(wh)
            except Exception as exc:  # pragma: no cover - warehouse schema drift
                print(f"  (warehouse found but unreadable: {exc}; using synthetic)")
        elif source == "warehouse":
            raise FileNotFoundError(
                "No companion warehouse found. Run the modern-data-stack-analytics project first, "
                "or use --source synthetic."
            )
    return make_synthetic(weeks=weeks)
