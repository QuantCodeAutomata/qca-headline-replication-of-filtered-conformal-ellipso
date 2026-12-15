# Filtered Conformal Ellipsoids for Multivariate Time-Series Uncertainty Quantification

## Overview

This project implements **filtered conformal prediction** using structured ellipsoidal prediction regions for multivariate spatiotemporal time series. Rather than producing marginal prediction intervals per sensor, the method builds joint ellipsoids over all sensors simultaneously, accounting for cross-sensor covariance through a Graph Neural Flow (GNF) backbone with low-rank-plus-diagonal covariance parameterization.

The key contributions are:

- **Graph Neural Flow (GNF)**: A graph-conditioned recurrent model that outputs per-step Gaussian parameters `(μ_t, Σ_t)` where `Σ_t = diag(d_t) + L_t Lᵀ_t` is a structured low-rank covariance.
- **Woodbury-accelerated score computation**: Mahalanobis nonconformity scores computed in `O(Nr²)` via the Woodbury identity instead of `O(N³)`.
- **Filtered conformal quantile**: A calibration-set quantile on the Mahalanobis scores with finite-sample coverage guarantee.
- **Adaptive Conformal Inference (ACI)**: An online variant that tracks distribution shift by adjusting `α_t` after each step.
- **Diagnostics**: Bures–Wasserstein distance between predicted and empirical covariance distributions, plus integrated autocorrelation time of the indicator series to measure residual exchangeability violations.

---

## Repository Layout

```
project/
├── data/
│   ├── preprocessing.py        # Sentinel removal, imputation, splits, adjacency
│   └── raw/                    # Raw data (gitignored)
├── src/
│   ├── conformal.py            # Scores, quantiles, ACI, volume/width surrogates
│   ├── diagnostics.py          # Bures-Wasserstein, matrix sqrt, autocorrelation
│   ├── metrics.py              # Log-volume, Mahalanobis, aggregation helpers
│   └── models/
│       └── gnf.py              # GNFModel and run_gnf_inference
├── exp/
│   ├── train_gnf.py            # Training script with NLL loss
│   ├── run_conformal.py        # Static conformal calibration + evaluation
│   ├── run_aci.py              # Online ACI evaluation
│   └── run_ablations.py        # Rank r and graph ablations
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py
│   ├── test_conformal.py
│   ├── test_gnf.py
│   ├── test_diagnostics.py
│   └── test_metrics.py
├── results/
│   └── RESULTS.md              # Filled-in experimental results
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

Python 3.10+ is required.

```bash
git clone <repo-url>
cd project
pip install -r requirements.txt
```

---

## Data

### Expected Format

Raw sensor data should be placed at `data/raw/` as a `(T, N)` NumPy array or CSV, where `T` is the number of timesteps and `N` is the number of sensor nodes. A spatial distance matrix of shape `(N, N)` is required to build the graph adjacency.

### Preprocessing Pipeline

`data/preprocessing.py` exposes the full pipeline:

| Function | Description |
|---|---|
| `sentinel_to_nan(data, sentinel=-99.0)` | Replace sentinel fill values with `NaN` |
| `remove_leading_trailing_missing(data)` | Strip all-NaN rows from head and tail |
| `impute_missing(data, train_end_idx, max_ffill)` | Forward-fill short gaps; median-fill long gaps using training statistics |
| `chronological_split(T, fractions)` | Return `{train, val, cal, test}` index pairs without shuffling |
| `select_busiest_k(data, k)` | Return indices of the `k` nodes with highest mean absolute activity |
| `zscore_normalize(data, time_idx, node_idx)` | Z-score using training-set mean and std; return `(normalized, means, stds)` |
| `normalize_adjacency(A)` | Symmetric normalized adjacency `D̃^{-½}(A+I)D̃^{-½}` |
| `build_gaussian_kernel_adjacency(distances, selected, sigma, threshold)` | Gaussian kernel weights; threshold and re-normalize |

### Chronological Splits

Default fractions (configurable):

| Split | Fraction |
|---|---|
| Train | 60 % |
| Validation | 10 % |
| Calibration | 15 % |
| Test | 15 % |

---

## Model: Graph Neural Flow (GNF)

`src/models/gnf.py`

The GNF processes the graph-structured time series autoregressively. At each step `t`:

1. **Graph convolution** of `Y_{t-1}` via the normalized adjacency `Â` → spatial features.
2. **GRU update** combining spatial features with the previous hidden state `h_{t-1}` → `h_t`.
3. **Output heads** applied to `h_t`:
   - `μ_t ∈ ℝᴺ` (mean prediction)
   - `d_t ∈ ℝᴺ_{>0}` (diagonal via softplus)
   - `L_t ∈ ℝᴺˣʳ` (low-rank factor, raw)

The covariance is `Σ_t = diag(d_t) + L_t Lᵀ_t`.

### Woodbury Utilities (on `GNFModel`)

```python
model.woodbury_inverse(d, L)       # (N×N) inverse via matrix determinant lemma
model.log_det_diag_plus_lr(d, L)   # log|Σ| via matrix determinant lemma
```

Both run in `O(Nr²)` for `r ≪ N`.

### Training

```bash
python exp/train_gnf.py \
    --data_path data/processed/sensors.npy \
    --adj_path  data/processed/adjacency.npy \
    --h 64 --r 4 --epochs 200 --lr 1e-3 \
    --output_dir results/gnf_checkpoints/
```

The training loss is the negative log-likelihood under `𝒩(μ_t, Σ_t)` summed over the training window.

---

## Conformal Prediction

`src/conformal.py`

### Nonconformity Score

For each calibration timestep `t`, the score is the Mahalanobis distance:

```
s_t = (Y_t - μ_t)ᵀ Σ_t⁻¹ (Y_t - μ_t)
```

computed via the Woodbury identity in `compute_mahalanobis_scores`.

### Static Conformal Quantile

```python
qhat = conformal_quantile(cal_scores, alpha=0.1)
```

Returns the `⌈(1-α)(1 + 1/|cal|)⌉`-th order statistic.

### Ellipsoid Coverage

The prediction ellipsoid at time `t` is:

```
ℰ_t = { y : (y - μ_t)ᵀ Σ_t⁻¹ (y - μ_t) ≤ q̂ }
```

`evaluate_ellipsoid_coverage` returns the per-step binary coverage vector.

### Adaptive Conformal Inference (ACI)

```bash
python exp/run_aci.py --alpha 0.1 --gamma 0.005
```

`ACIWrapper` maintains a running `α_t` that increases after a miss and decreases after a hit, targeting long-run coverage `1 - α`.

### Volume and Width Surrogates

| Function | Description |
|---|---|
| `compute_normalized_log_volume(ds, Ls, qhat, N)` | `log(q̂^{N/2}) + ½ log|Σ_t| + log V_N` |
| `compute_width_surrogate(ds, Ls, qhat, N)` | Mean predicted std scaled by `√q̂` |

---

## Running Experiments

### 1. Static Conformal

```bash
python exp/run_conformal.py \
    --checkpoint results/gnf_checkpoints/model.pt \
    --data_path  data/processed/sensors.npy \
    --adj_path   data/processed/adjacency.npy \
    --alpha 0.1
```

### 2. ACI (Online Adaptive)

```bash
python exp/run_aci.py \
    --checkpoint results/gnf_checkpoints/model.pt \
    --data_path  data/processed/sensors.npy \
    --adj_path   data/processed/adjacency.npy \
    --alpha 0.1 --gamma 0.005
```

### 3. Ablations

```bash
python exp/run_ablations.py \
    --checkpoint results/gnf_checkpoints/model.pt \
    --data_path  data/processed/sensors.npy \
    --adj_path   data/processed/adjacency.npy \
    --ranks 0 1 2 4 8
```

---

## Testing

```bash
pytest tests/ -v
```

Individual test modules:

```bash
pytest tests/test_preprocessing.py -v
pytest tests/test_conformal.py      -v
pytest tests/test_gnf.py            -v
pytest tests/test_diagnostics.py    -v
pytest tests/test_metrics.py        -v
```

---

## Diagnostics

`src/diagnostics.py`

| Function | Description |
|---|---|
| `matrix_sqrt_sym(S)` | Symmetric matrix square root via eigendecomposition |
| `bures_wasserstein_distance(m1,S1,m2,S2)` | `W₂` distance between two Gaussians |
| `integrated_autocorrelation_time(x)` | `τ_int` and effective sample size of a scalar series |
| `estimate_indicator_dependence(scores, qhat)` | Empirical miss-rate and `τ_int` of the indicator process |

The Bures–Wasserstein distance is:

```
W₂²(𝒩(m₁,Σ₁), 𝒩(m₂,Σ₂)) = ‖m₁-m₂‖² + BW²(Σ₁,Σ₂)
BW²(Σ₁,Σ₂) = tr(Σ₁) + tr(Σ₂) - 2 tr((Σ₁^½ Σ₂ Σ₁^½)^½)
```

---

## Metrics

`src/metrics.py`

| Function | Description |
|---|---|
| `log_unit_ball_volume(N)` | `log(π^{N/2} / Γ(N/2+1))` |
| `woodbury_mahalanobis(r, d, L)` | `rᵀ(D+LLᵀ)⁻¹r` via Woodbury |
| `log_det_diag_plus_lr(d, L)` | `log\|D+LLᵀ\|` via matrix determinant lemma |
| `compute_trace_cov(d, L)` | `tr(D+LLᵀ)` |
| `at_target_coverage(coverage, alpha)` | `coverage >= 1 - alpha` |
| `aggregate_results(results)` | Mean/std over a list of per-run result dicts |

---

## Configuration

Key hyperparameters and their defaults:

| Parameter | Default | Description |
|---|---|---|
| `h` | 64 | GRU hidden dimension |
| `r` | 4 | Low-rank factor columns |
| `alpha` | 0.1 | Miscoverage target |
| `gamma` | 0.005 | ACI step size |
| `max_ffill` | 3 | Max gap length for forward fill |
| `k` | 50 | Number of busiest sensors to select |
| `sigma` | auto | Gaussian kernel bandwidth (median heuristic) |
| `threshold` | 0.1 | Adjacency sparsification threshold |

---

## License

MIT

---

Generated by [QuantCode Automata](https://qca.limex.pro).
