# Modeling Specification

## Notation

For channel *c* and week *t*, let `x[c,t]` be spend. The observed outcome `y[t]`
(e.g. new accounts) is modeled as baseline plus the sum of transformed channel effects.

## 1. Adstock (carryover)

Geometric adstock with retention `α ∈ (0, 1)` and max lag `L`:

```
adstock(x)[t] = Σ_{l=0}^{L-1} α^l · x[t-l]   (normalized by Σ α^l)
```

Higher `α` → longer carryover. Normalization keeps the transform on the same scale as spend
so coefficients stay interpretable.

## 2. Saturation (diminishing returns)

Hill saturation with half-saturation point `κ` and slope `s`:

```
hill(x) = x^s / (κ^s + x^s)   ∈ [0, 1)
```

A logistic alternative `1 − exp(−λ·x)` is also provided. Saturation is what makes the
response curve concave and gives the optimizer a meaningful "where do returns flatten" signal.

## 3. Response model

```
y[t] = intercept + Σ_c β_c · hill( adstock(x[c]) ; κ_c, s_c ) + ε[t]
ε[t] ~ Normal(0, σ)
```

### Priors (Bayesian backend)

| Parameter | Prior | Rationale |
|---|---|---|
| `α_c` (adstock) | `Beta(3, 3)` | Centered, bounded on (0,1); carryover is rarely extreme |
| `κ_c` (half-sat) | `HalfNormal(scale = median spend)` | Positive, scaled to the channel |
| `β_c` (effect) | `HalfNormal` | **Non-negative** — spend cannot reduce outcome |
| `intercept` | `Normal(mean y, sd y)` | Organic baseline |
| `σ` | `HalfNormal` | Observation noise |

Non-negativity on `β` is the single most important prior: it encodes the domain fact that
marketing spend has non-negative incremental effect and stabilizes an otherwise ill-posed fit.

## 4. Identifiability & caveats

- **Collinear spend** (channels that move together) is the core threat; priors + adstock
  regularize but cannot fully separate perfectly correlated channels.
- MMM estimates **correlation-adjusted association**, not a randomized causal effect. It should
  be triangulated with geo experiments / incrementality tests where stakes are high.
- Short histories under-identify adstock; `L` is capped and `α` is regularized accordingly.

## 5. Validation

- **Ground-truth recovery:** the synthetic generator uses known `(α, κ, s, β)`; tests assert the
  estimator recovers channel rank-ordering and non-negative effects.
- **Posterior predictive checks:** fitted vs. actual outcome over time.
- **R-hat / divergences:** sampler diagnostics reported via ArviZ.

## 6. Budget optimization

Given fitted per-channel response `f_c(s) = β_c · hill(s; κ_c, s_c)`, allocate a fixed total
budget `B` to maximize predicted outcome:

```
maximize   Σ_c f_c(s_c)
subject to Σ_c s_c = B,   s_c ≥ 0
```

Solved with SciPy SLSQP. Because each `f_c` is concave over the operating range, the optimum
equalizes **marginal** returns across channels (spend flows out of saturated channels into
under-saturated ones) — the economically correct allocation rule.
