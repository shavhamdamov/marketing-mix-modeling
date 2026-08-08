# Marketing Mix Modeling — Bayesian MMM + Budget Optimizer

> Measure the incremental contribution of each marketing channel with a **Bayesian media mix
> model** (geometric adstock + Hill saturation), then **reallocate budget** to the point of
> maximum return using a constrained optimizer.
>
> Answers the two questions every CMO/CFO actually asks:
> **"What did each channel really drive?"** and **"Where should the next dollar go?"**

<p align="left">
  <img src="https://img.shields.io/badge/PyMC-Bayesian-3776AB?style=flat-square&logo=python&logoColor=white" alt="PyMC">
  <img src="https://img.shields.io/badge/SciPy-optimize-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white" alt="CI">
</p>

---

## Why this exists

Attribution based on last-click systematically misreads marketing. MMM takes the opposite,
top-down view: regress a business outcome (new accounts / revenue) on marketing spend, while
correctly modeling two realities that break naive regression:

- **Adstock (carryover):** today's spend keeps working for weeks.
- **Saturation (diminishing returns):** the 10th impression is worth less than the 1st.

A Bayesian formulation adds what leadership needs most — **uncertainty intervals** on every
channel's ROI, so decisions come with a confidence range rather than a single fragile point.

## What it produces

1. **Channel contributions** — incremental outcome attributable to each channel, with credible intervals.
2. **Response curves** — spend → outcome for each channel, showing where returns flatten.
3. **A budget recommendation** — the reallocation that maximizes total predicted outcome for the same spend.

```
Example output (synthetic data):
  Reallocating $50k/wk of budget →  +12.4% predicted new accounts
  paid_search   $18k → $23k   (under-saturated, high marginal ROI)
  paid_social   $12k → $14k
  display       $ 9k → $ 5k   (saturated, low marginal ROI)
  ...
```

## Data

The default demo runs on a **self-contained synthetic generator with known ground-truth**
adstock/saturation/effect parameters, so you can watch the model *recover the true channel
effects* — the only honest way to validate an MMM (`--source synthetic`).

It can also read the **`mart_channel_performance`** table from the companion
[`modern-data-stack-analytics`](https://github.com/shavhamdamov/modern-data-stack-analytics)
project (`--source warehouse`), which is **wired end-to-end**: that project's generator drives
account acquisitions from each channel's adstocked, saturated spend, so the warehouse contains
genuine media-driven variation. Pointed at it, this MMM recovers real, separable channel effects
(**R² ≈ 0.39**) and produces a sensible reallocation. It's a lower R² than the synthetic path
because the warehouse models weekly aggregates over daily-generated, Poisson-noisy acquisitions —
exactly the grain-and-noise reality that makes MMM on operational data harder than on a textbook.

## Quickstart

```bash
make setup                 # venv + install
make run                   # end-to-end: load data -> fit -> optimize -> save plots
make test                  # unit tests (transforms + optimizer + data)
```

Run a specific backend:

```bash
python -m mmm.run --backend bayesian   # full PyMC posterior (headline method)
python -m mmm.run --backend nnls       # fast non-negative least squares (quick demo / CI)
```

## How it works

```mermaid
flowchart LR
    D["Weekly spend by channel<br/>+ outcome"] --> A["Adstock<br/>(geometric carryover)"]
    A --> S["Saturation<br/>(Hill curve)"]
    S --> M["Bayesian regression<br/>(PyMC)"]
    M --> C["Channel contributions<br/>+ credible intervals"]
    M --> R["Response curves"]
    R --> O["Budget optimizer<br/>(SciPy SLSQP)"]
    O --> REC["Reallocation<br/>recommendation"]
```

See [MODELING.md](MODELING.md) for the full specification — priors, identifiability, and the
optimization formulation.

## Project layout

| Path | What |
|---|---|
| [`src/mmm/transforms.py`](src/mmm/transforms.py) | Geometric adstock + Hill / logistic saturation (pure NumPy) |
| [`src/mmm/data.py`](src/mmm/data.py) | Loads the warehouse mart, or generates ground-truth synthetic data |
| [`src/mmm/model.py`](src/mmm/model.py) | Bayesian MMM (PyMC) + fast NNLS estimator |
| [`src/mmm/optimize.py`](src/mmm/optimize.py) | Constrained budget optimizer over fitted response curves |
| [`src/mmm/plots.py`](src/mmm/plots.py) | Response curves, contributions, allocation charts |
| [`src/mmm/run.py`](src/mmm/run.py) | End-to-end CLI |

## Tech

Python · PyMC · ArviZ · SciPy · NumPy · pandas · matplotlib · GitHub Actions

## Note on rigor

MMM is only as credible as its assumptions. This implementation is deliberately explicit about
priors, identifiability limits, and validation (posterior predictive checks, ground-truth
recovery on synthetic data). It builds on ideas popularized by PyMC-Marketing and Google's
Meridian, implemented from first principles to make the mechanics inspectable.

## License

Synthetic data only. [MIT](LICENSE).
