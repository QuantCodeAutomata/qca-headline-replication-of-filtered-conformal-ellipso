# Project: Conformal Prediction on Traffic Graphs

## Structure

```
data/
  __init__.py          (empty)
  preprocessing.py     Full preprocessing pipeline for METR-LA / PEMS-BAY
  synthetic.py         GRSSF synthetic data generator (5 tracks A–E)

src/
  __init__.py          (empty)
  graph.py             Graph utilities: normalize_adjacency, spectral_norm, compute_lambda_max
  metrics.py           Low-rank covariance algebra + aggregation helpers
  conformal.py         Split conformal calibration for ellipsoidal prediction sets
  diagnostics.py       Theory audit: BW distance, contraction rates, IAT, Kalman
  models/
    __init__.py        (empty)
    gnf.py             GNF (Graph Neural Filter): GCN + GRU + low-rank-plus-diag covariance
    baselines.py       DiagGRU, GCNRank0, KalmanFCP, StaticCGIF
```

## Key Conventions

- **Adjacency normalization**: D̃^{-½}(A+I)D̃^{-½} — used throughout (preprocessing, synthetic, models)
- **Chronological split**: 70/10/10/10 (train/val/cal/test)
- **Missing data**: sentinel → NaN → forward-fill ≤3 steps, else training median
- **Z-score**: fit on training block, apply to all splits
- **Gaussian kernel adjacency**: σ_d = std of non-zero distances; threshold κ=0.1

## Model Interfaces

### GNFModel (src/models/gnf.py)
```python
model = GNFModel(N, h=32, r=4, eps_d=1e-4)
mu, d, L, h_t = model.forward_step(x_t, h_prev, A_tilde)  # single step
mus, ds, Ls, h_final = model.run_sequence(Y, A_tilde, h_init, teacher_forcing=True)
nll = model.gaussian_nll(y, mu, d, L)   # uses Woodbury + det lemma
Sigma = model.compute_cov(d, L)         # diag(d) + L L^T

# Training / inference
model = train_gnf(model, Y_train, A_tilde, n_epochs=60, ...)
mus, ds, Ls, h_final = run_gnf_inference(model, Y, A_tilde)
```
- r=0 → diagonal-only covariance (W_L is None; L returned as (N,0) zeros)
- GRU update-gate bias initialized to 1.0 for training stability

### DiagGRU (no graph, diagonal covariance)
```python
m = DiagGRU(N, h=32, eps_d=1e-4)
mus, ds, h_final = m.run_sequence(Y, h_init, teacher_forcing=True)
m = train_diag_gru(m, Y_train, n_epochs=60, ...)
```

### GCNRank0 (GCN + diagonal covariance)
```python
m = GCNRank0(N, h=32, eps_d=1e-4)
mus, ds, h_final = m.run_sequence(Y, A_tilde, h_init, teacher_forcing=True)
m = train_gcn_rank0(m, Y_train, A_tilde, n_epochs=60, ...)
```

### KalmanFCP (steady-state Kalman)
```python
kf = KalmanFCP(N, A_tilde, rho_scale=0.8, sigma_Q=1.0, sigma_R=1.0)
kf.compute_steady_state()              # DARE via Riccati iteration
mus, Sigmas, m_final = kf.run_inference(Y)  # one-step-ahead predictions
```
- F = rho_scale * A_tilde / λ_max(A_tilde)
- C = I_N, Q = σ_Q² I, R = σ_R² I

### StaticCGIF (training-block statistics only)
```python
s = StaticCGIF()
s.fit(Y_train)
means, covs = s.predict(Y)   # constant (T, N) / (T, N, N)
```

## Conformal Calibration (src/conformal.py)

Covariance structure throughout: Σ = diag(d) + L L^T (low-rank-plus-diagonal).
All Mahalanobis scores use the Woodbury identity; log-det uses the matrix
determinant lemma — both O(N k²) instead of O(N³).

```python
# Calibration
scores = compute_mahalanobis_scores(Y, mus, ds, Ls, warmup=50)  # (T-warmup,)
qhat   = conformal_quantile(scores, alpha=0.1)   # ⌈(m+1)(1-α)⌉-th order stat

# Coverage & metrics
cov  = evaluate_ellipsoid_coverage(Y, mus, ds, Ls, qhat)       # (T,) binary
m    = compute_metrics(Y_test, mus, ds, Ls, qhat)              # coverage/width/log_volume
wid  = compute_width_surrogate(ds, Ls, qhat, N)                # mean √q̂ √(tr Σ)/√N
lvol = compute_normalized_log_volume(ds, Ls, qhat, N)          # mean (1/N)log κ_N + …

# Full-covariance variant
scores_fc = compute_mahalanobis_scores_full_cov(Y, mus, Sigmas, warmup=50)

# ACI adaptive wrapper
aci = ACIWrapper(alpha=0.1, gamma=0.005)
aci.update(missed=True)    # alpha_t += gamma*(1-alpha) → increases on miss
aci.update(missed=False)   # alpha_t += gamma*(0-alpha) → decreases on hit
thr = aci.get_threshold(cal_scores)
```

**conformal_quantile**: index = clamp(⌈(m+1)(1−α)⌉, 1, m) — never returns ±∞.

## Metrics Primitives (src/metrics.py)

```python
log_unit_ball_volume(N)           # (N/2)log π − log Γ(N/2+1)
woodbury_mahalanobis(r, d, L)     # r^T (D+LL^T)^{-1} r via Woodbury
log_det_diag_plus_lr(d, L)        # Σ log d_i + log det(I+L^T D^{-1} L)
compute_trace_cov(d, L)           # Σ d_i + ‖L‖_F²
at_target_coverage(cov, alpha=0.1, tol=0.005)   # cov >= 1-alpha-tol
aggregate_results(list_of_dicts)  # mean/std of coverage, width, log_volume
```

## Theory Diagnostics (src/diagnostics.py)

```python
# Matrix square root (eigendecomposition + eigenvalue floor)
S_half = matrix_sqrt_sym(S, eps_floor=1e-4)

# Bures–Wasserstein distance between Gaussians
d_G = bures_wasserstein_distance(m1, S1, m2, S2)
# = sqrt(‖m1-m2‖² + tr S1 + tr S2 - 2 tr(S1^½ S2 S1^½)^½)

# Emitted-law / observable-metric contraction (need frozen GNFModel)
rho = estimate_emitted_law_contraction(model, Y_seq, A_tilde,
          n_perturbations=10, perturb_norm=1.0, burnin=50)
rho = estimate_observable_metric_contraction(model, Y_seq, A_tilde,
          horizon=10, n_perturbations=10, burnin=50)

# Score forgetting (KS-distance exponential fit)
rho_score = estimate_score_forgetting(scores, max_lag=50)  # ∈ [0,1]

# Indicator autocovariance decay + IAT
rho_G, tau_int = estimate_indicator_dependence(scores, qhat, max_lag=50)

# IAT with initial-positive-sequence truncation (Geyer 1992)
tau_int, ess = integrated_autocorrelation_time(x, max_lag=200)

# Kalman closed-loop: A_cl = (I-KC)F → σ_1(A_cl)
s1 = kalman_closed_loop_contraction(F, K, C)
```

**Contraction estimation**: both emitted-law functions perturb h_0 by a
random unit vector (scaled to perturb_norm), run two teacher-forced
trajectories through Y_seq, compute d_G at each step, then fit
log d_G(t) ~ c − ρ̂ t by OLS (after burnin).

## GRSSF Synthetic Generator (data/synthetic.py)

```python
result = generate_grssf_sequence(N, T, track, seed)
# result keys: observations (T,N), states (T,N), adj (N,N), F (N,N),
#              sigma_Q, sigma_R, rho_scale, track
```

Tracks: A=baseline, B=high process noise, C=high obs noise, D=slow dynamics, E=smooth

## Training Notes

- All RNN models use truncated BPTT with random windows (batch_size windows × bptt steps)
- h_0 = 0 at start of each mini-batch window
- Adam optimizer + infinity-norm gradient clipping
- Teacher forcing throughout training
- Models returned in eval() mode after training
