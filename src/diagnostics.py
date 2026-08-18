"""Theory audit diagnostics for filtered conformal ellipsoids.

Implements tools for empirically verifying the contractivity and forgetting
conditions that underpin the theoretical guarantees:

* Bures–Wasserstein distance between Gaussian laws
* Emitted-law contraction rate estimation (GNF hidden-state divergence)
* Observable predictive-law metric contraction
* Score-distribution forgetting (KS-based exponential decay)
* Threshold-indicator autocovariance and integrated autocorrelation time
* Kalman closed-loop spectral contraction
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg as sla
from scipy.stats import ks_2samp
import statsmodels.regression.linear_model as smOLS
import statsmodels.tools as smtools


# ---------------------------------------------------------------------------
# Matrix square root
# ---------------------------------------------------------------------------

def matrix_sqrt_sym(S: np.ndarray, eps_floor: float = 1e-4) -> np.ndarray:
    """Symmetric matrix square root via eigendecomposition.

    Computes S^{1/2} = Q diag(√max(λ_i, ε)) Q^T where S = Q Λ Q^T.
    Eigenvalue flooring at ``eps_floor`` guards against numerical
    negative-semi-definiteness.

    Parameters
    ----------
    S : np.ndarray, shape (N, N)
        Symmetric positive-(semi)definite matrix.
    eps_floor : float
        Minimum eigenvalue before taking the square root (default 1e-4).

    Returns
    -------
    np.ndarray, shape (N, N)
        S^{1/2}, symmetric and positive semi-definite.

    Raises
    ------
    ValueError
        If S is not square or eps_floor is negative.
    """
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f"S must be a square matrix, got shape {S.shape}.")
    if eps_floor < 0:
        raise ValueError(f"eps_floor must be >= 0, got {eps_floor}.")

    eigvals, eigvecs = sla.eigh(S)          # ascending eigenvalues
    eigvals_floored = np.maximum(eigvals, eps_floor)
    return eigvecs @ np.diag(np.sqrt(eigvals_floored)) @ eigvecs.T


# ---------------------------------------------------------------------------
# Bures–Wasserstein distance
# ---------------------------------------------------------------------------

def bures_wasserstein_distance(
    m1: np.ndarray,
    S1: np.ndarray,
    m2: np.ndarray,
    S2: np.ndarray,
    eps_floor: float = 1e-4,
) -> float:
    """Bures–Wasserstein distance between two Gaussian distributions.

    The squared distance is:

        d_G^2 = ‖m1 − m2‖^2 + tr(S1) + tr(S2) − 2 tr((S1^{1/2} S2 S1^{1/2})^{1/2})

    The trace term is evaluated by forming M = S1^{1/2} S2 S1^{1/2} (symmetric),
    eigendecomposing M, flooring eigenvalues at ``eps_floor``, and summing
    √λ_i(M).

    Parameters
    ----------
    m1, m2 : np.ndarray, shape (N,)
        Mean vectors of the two distributions.
    S1, S2 : np.ndarray, shape (N, N)
        Positive-(semi)definite covariance matrices.
    eps_floor : float
        Eigenvalue floor applied inside both matrix square roots (default 1e-4).

    Returns
    -------
    float
        d_G ≥ 0.

    Raises
    ------
    ValueError
        If array shapes are inconsistent.
    """
    m1, m2 = np.asarray(m1, dtype=float), np.asarray(m2, dtype=float)
    S1, S2 = np.asarray(S1, dtype=float), np.asarray(S2, dtype=float)
    N = m1.shape[0]

    if m2.shape != (N,) or S1.shape != (N, N) or S2.shape != (N, N):
        raise ValueError(
            f"Shape mismatch: m1 {m1.shape}, m2 {m2.shape}, "
            f"S1 {S1.shape}, S2 {S2.shape}."
        )

    # Mean-shift contribution
    mean_sq = float(np.dot(m1 - m2, m1 - m2))

    # Covariance contribution: tr(S1) + tr(S2) - 2 tr((S1^{1/2} S2 S1^{1/2})^{1/2})
    S1_half = matrix_sqrt_sym(S1, eps_floor=eps_floor)
    M = S1_half @ S2 @ S1_half               # symmetric PSD

    # tr(M^{1/2}) = sum of sqrt(eigenvalues of M)
    eigvals_M = sla.eigh(M, eigvals_only=True)
    eigvals_M_floored = np.maximum(eigvals_M, 0.0)
    tr_sqrt_M = float(np.sum(np.sqrt(eigvals_M_floored)))

    cov_sq = np.trace(S1) + np.trace(S2) - 2.0 * tr_sqrt_M

    dG_sq = mean_sq + cov_sq
    # Guard against small negative values from floating-point errors
    return float(np.sqrt(max(0.0, dG_sq)))


# ---------------------------------------------------------------------------
# Internal helpers for trajectory contraction
# ---------------------------------------------------------------------------

def _run_two_trajectories(
    model,
    Y_seq: np.ndarray,
    A_tilde: np.ndarray,
    h0: "torch.Tensor",
    h0_prime: "torch.Tensor",
    device: str,
    stride: int = 5,
) -> np.ndarray:
    """Run the GNF from two perturbed initial hidden states.

    Both trajectories receive identical teacher-forced inputs (Y_seq).
    Returns BW distances at strided timesteps to reduce computation.
    ``dG[i]`` = d_G(P_{i*stride}^h, P_{i*stride}^{h'}).

    Parameters
    ----------
    stride : int
        Compute BW distance every ``stride`` steps (default 5).
    """
    import torch

    T, N = Y_seq.shape
    Y_t = torch.tensor(Y_seq, dtype=torch.float32, device=device)
    A_t = torch.tensor(A_tilde, dtype=torch.float32, device=device)
    zeros = torch.zeros(N, dtype=torch.float32, device=device)

    h = h0.clone()
    h_p = h0_prime.clone()

    dG_list = []

    with torch.no_grad():
        for t in range(T):
            x_t = zeros if t == 0 else Y_t[t - 1]

            mu, d, L, h = model.forward_step(x_t, h, A_t)
            mu_p, d_p, L_p, h_p = model.forward_step(x_t, h_p, A_t)

            if t % stride == 0:
                S1 = (torch.diag(d) + L @ L.T).cpu().numpy()
                S2 = (torch.diag(d_p) + L_p @ L_p.T).cpu().numpy()
                dG_list.append(bures_wasserstein_distance(
                    mu.cpu().numpy(), S1, mu_p.cpu().numpy(), S2
                ))

    return np.array(dG_list)


def _fit_log_decay(
    values: np.ndarray,
    burnin: int = 0,
    stride: int = 1,
    rel_threshold: float = 1e-3,
) -> float:
    """Fit exp(-ρ t) to informative range of ``values`` via OLS on log scale.

    Instead of fitting the tail (which quickly hits the numerical floor for
    fast-decaying sequences), this function fits *only the early range* where
    values are above ``rel_threshold * max(values)``.  The OLS t-axis is in
    stride-step units; the returned rate is corrected to per-*timestep* units:

        ρ̂ = exp(slope / stride)

    Parameters
    ----------
    values : np.ndarray
        Non-negative sequence of distances/metrics indexed by stride step.
    burnin : int
        Number of *stride-step* entries to skip at the start (default 0).
    stride : int
        Number of raw timesteps per stride step; used to convert the fitted
        per-stride-step slope to a per-timestep rate (default 1).
    rel_threshold : float
        Values below ``rel_threshold * values.max()`` are considered noise
        floor and excluded from the fit (default 1e-3).

    Returns
    -------
    float
        Per-*timestep* contraction rate ρ̂ ∈ [0, 1].
        Returns 1.0 if fewer than 2 valid points remain (no detectable decay).
    """
    y = values[burnin:]
    if len(y) < 2:
        return 1.0

    peak = y.max()
    threshold = max(rel_threshold * peak, 1e-12)
    valid = (y > threshold) & np.isfinite(y)
    if valid.sum() < 2:
        # All values at noise floor – no decay detected in informative range
        return 1.0

    t = np.arange(len(y), dtype=float)
    slope, _ = np.polyfit(t[valid], np.log(y[valid]), 1)
    # slope is per stride-step; convert to per-timestep
    per_step_slope = slope / float(stride)
    return float(np.clip(np.exp(per_step_slope), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Emitted-law contraction
# ---------------------------------------------------------------------------

def estimate_emitted_law_contraction(
    model,
    Y_seq: np.ndarray,
    A_tilde: np.ndarray,
    n_perturbations: int = 10,
    perturb_norm: float = 1.0,
    burnin: int = 50,
    device: str = "cpu",
) -> float:
    """Estimate the emitted-law contraction rate ρ̂_{d_G}.

    For each random perturbation direction δ (‖δ‖ = ``perturb_norm``):

    1. Start from h_0 (zeros) and h_0' = h_0 + δ.
    2. Propagate both hidden states through Y_seq with teacher forcing.
    3. At each step t, compute d_G(P_t^h, P_t^{h'}).
    4. Fit log d_G(t) ~ c − ρ̂ t (OLS on log scale after burnin).

    Returns the mean ρ̂ over all perturbations.

    Parameters
    ----------
    model : GNFModel
        Frozen GNF model (should be in eval mode).
    Y_seq : np.ndarray, shape (T, N)
        Observation sequence used as teacher-forced input.
    A_tilde : np.ndarray, shape (N, N)
        Symmetrically normalised adjacency.
    n_perturbations : int
        Number of independent random perturbation directions (default 10).
    perturb_norm : float
        L2 norm of the initial hidden-state perturbation (default 1.0).
    burnin : int
        Steps to skip before fitting the decay (default 50).
    device : str
        Torch device string (default ``'cpu'``).

    Returns
    -------
    float
        Estimated per-step contraction rate ρ̂ ∈ [0, 1].
    """
    import torch

    model.eval()
    model = model.to(device)

    stride = 5  # stride used inside _run_two_trajectories (default)
    effective_burnin = max(0, burnin // stride)

    h0 = model.init_hidden(1).to(device)
    rates = []

    for _ in range(n_perturbations):
        delta = torch.randn_like(h0)
        delta = delta / (delta.norm() + 1e-12) * perturb_norm
        h0_prime = h0 + delta

        dG = _run_two_trajectories(model, Y_seq, A_tilde, h0, h0_prime, device,
                                   stride=stride)
        rho = _fit_log_decay(dG, burnin=effective_burnin, stride=stride)
        rates.append(rho)

    return float(np.mean(rates)) if rates else 0.0


# ---------------------------------------------------------------------------
# Observable predictive-law metric contraction
# ---------------------------------------------------------------------------

def estimate_observable_metric_contraction(
    model,
    Y_seq: np.ndarray,
    A_tilde: np.ndarray,
    horizon: int = 10,
    n_perturbations: int = 10,
    perturb_norm: float = 1.0,
    burnin: int = 50,
    device: str = "cpu",
) -> float:
    """Estimate the observable predictive-law metric contraction rate.

    The observable metric at time t is:

        D_{θ,L_o}(h_t, h_t') = Σ_{ℓ=0}^{L_o−1} d_G(P_{t+ℓ}^h, P_{t+ℓ}^{h'})

    where P_{t+ℓ} are the one-step-ahead Gaussian outputs of the model.

    D_{θ,L_o}(t) is estimated from the sequential d_G series via a rolling
    window of length ``horizon``.  The contraction rate is then estimated
    by fitting log D_{θ,L_o}(t) ~ c − ρ̂ t after burnin.

    Parameters
    ----------
    model : GNFModel
        Frozen GNF model.
    Y_seq : np.ndarray, shape (T, N)
        Teacher-forced input sequence.
    A_tilde : np.ndarray, shape (N, N)
        Symmetrically normalised adjacency.
    horizon : int
        Look-ahead window L_o (default 10).
    n_perturbations : int
        Number of random perturbation directions (default 10).
    perturb_norm : float
        L2 norm of initial perturbation (default 1.0).
    burnin : int
        Transient steps to skip (default 50).
    device : str
        Torch device (default ``'cpu'``).

    Returns
    -------
    float
        Estimated per-step contraction rate ρ̂ ∈ [0, 1].
    """
    import torch

    model.eval()
    model = model.to(device)

    T = Y_seq.shape[0]
    h0 = model.init_hidden(1).to(device)
    rates = []

    stride = 5  # stride used in _run_two_trajectories
    effective_burnin = max(1, burnin // stride)

    for _ in range(n_perturbations):
        delta = torch.randn_like(h0)
        delta = delta / (delta.norm() + 1e-12) * perturb_norm
        h0_prime = h0 + delta

        dG = _run_two_trajectories(model, Y_seq, A_tilde, h0, h0_prime, device, stride=stride)
        n_pts = len(dG)

        # Rolling window sums of length min(horizon, n_pts)
        win = min(horizon, max(1, n_pts // 4))
        n_windows = n_pts - win + 1
        if n_windows < 2:
            rho = _fit_log_decay(dG, burnin=min(effective_burnin, n_pts - 1),
                                 stride=stride)
        else:
            D_obs = np.array([dG[i: i + win].sum() for i in range(n_windows)])
            rho = _fit_log_decay(D_obs, burnin=min(effective_burnin, len(D_obs) - 1),
                                 stride=stride)
        rates.append(rho)

    return float(np.mean(rates)) if rates else 0.0


# ---------------------------------------------------------------------------
# Score-distribution forgetting
# ---------------------------------------------------------------------------

def estimate_score_forgetting(
    scores: np.ndarray,  # (T,) Mahalanobis scores after warmup
    max_lag: int = 50,
) -> float:
    """Estimate the score-forgetting rate ρ̂_score.

    For each lag k = 1, …, K (K = min(max_lag, T//2)), the Kolmogorov–
    Smirnov distance between {R_t}_{t<T−k} and {R_{t+k}}_{t<T−k} is
    computed.  An exponential model KS(k) ≈ A exp(−λ k) is then fit by
    OLS on the log scale, and the per-step decay rate ρ̂ = exp(−λ) ∈ [0, 1]
    is returned.

    Parameters
    ----------
    scores : np.ndarray, shape (T,)
        Mahalanobis scores after the warm-up period.
    max_lag : int
        Maximum lag to consider (default 50).

    Returns
    -------
    float
        Estimated per-step forgetting rate ρ̂ ∈ [0, 1].
        Returns 0.0 if insufficient data for fitting.
    """
    T = len(scores)
    K = min(max_lag, T // 2)
    if K < 2:
        return 0.0

    lags = np.arange(1, K + 1, dtype=float)
    ks_dists = np.array([
        ks_2samp(scores[: T - k], scores[k:]).statistic
        for k in range(1, K + 1)
    ])

    valid = (ks_dists > 1e-12) & np.isfinite(ks_dists)
    if valid.sum() < 2:
        return 0.0

    slope, _ = np.polyfit(lags[valid], np.log(ks_dists[valid]), 1)
    # slope ≈ −λ  →  decay rate per step = exp(slope) ≈ exp(−λ)
    return float(np.clip(np.exp(slope), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Integrated autocorrelation time
# ---------------------------------------------------------------------------

def integrated_autocorrelation_time(
    x: np.ndarray,  # (T,) time series
    max_lag: int = 200,
) -> tuple[float, float]:
    """Integrated autocorrelation time and effective sample size.

    Uses the initial-positive-sequence (IPS) truncation rule (Geyer 1992):
    autocorrelations are summed until the first non-positive value.

        τ_int = 1 + 2 Σ_{k=1}^{K} ρ_k

    where K is the IPS truncation index.

        ESS = T / τ_int

    Parameters
    ----------
    x : np.ndarray, shape (T,)
        Stationary (or approximately stationary) time series.
    max_lag : int
        Maximum lag considered for autocorrelation (default 200).

    Returns
    -------
    tau_int : float
        Integrated autocorrelation time (≥ 1).
    eff_sample_size : float
        Effective sample size T / τ_int (∈ (0, T]).
    """
    x = np.asarray(x, dtype=float)
    T = len(x)
    if T < 4:
        return 1.0, float(T)

    xc = x - x.mean()
    var = float(np.dot(xc, xc)) / T

    if var < 1e-14:
        return 1.0, float(T)

    K = min(max_lag, T - 1)
    tau_int = 1.0

    for k in range(1, K + 1):
        c_k = float(np.dot(xc[: T - k], xc[k:])) / T
        rho_k = c_k / var
        if rho_k <= 0.0:
            break
        tau_int += 2.0 * rho_k

    tau_int = max(tau_int, 1.0)
    eff_sample_size = min(float(T) / tau_int, float(T))
    return tau_int, eff_sample_size


# ---------------------------------------------------------------------------
# Threshold-indicator dependence
# ---------------------------------------------------------------------------

def estimate_indicator_dependence(
    scores: np.ndarray,  # (T,) Mahalanobis scores
    qhat: float,         # conformal threshold
    max_lag: int = 50,
) -> tuple[float, float]:
    """Estimate autocovariance-based dependence of the coverage indicator.

    Let I_t = 𝟙{R_t ≤ q̂} and p = E[I_t].  The lag-k autocovariance is

        Γ(k) = Cov(I_t, I_{t+k}) = E[(I_t − p)(I_{t+k} − p)].

    Geometric decay is fitted to |Γ(k)| via OLS on the log scale,
    giving ρ̂_Γ = exp(slope) ∈ [0, 1].

    The integrated autocorrelation time is computed via
    :func:`integrated_autocorrelation_time` applied to the I_t series.

    Parameters
    ----------
    scores : np.ndarray, shape (T,)
        Mahalanobis scores.
    qhat : float
        Conformal threshold.
    max_lag : int
        Maximum lag (default 50).

    Returns
    -------
    rho_hat_Gamma : float
        Estimated per-step autocovariance decay rate ∈ [0, 1].
    tau_int : float
        Integrated autocorrelation time of the indicator series (≥ 1).
    """
    I = (scores <= qhat).astype(float)
    T = len(I)
    p = I.mean()
    gamma0 = p * (1.0 - p)    # variance of a Bernoulli

    if gamma0 < 1e-12 or T < 4:
        return 0.0, 1.0

    K = min(max_lag, T - 1)
    lags = np.arange(1, K + 1, dtype=float)
    gammas = np.array([
        float(np.mean((I[: T - k] - p) * (I[k:] - p)))
        for k in range(1, K + 1)
    ])

    # --- geometric decay fit ---
    abs_gammas = np.abs(gammas)
    valid = (abs_gammas > 1e-12) & np.isfinite(abs_gammas)

    if valid.sum() < 2:
        rho_hat = 0.0
    else:
        slope, _ = np.polyfit(lags[valid], np.log(abs_gammas[valid]), 1)
        rho_hat = float(np.clip(np.exp(slope), 0.0, 1.0))

    # --- integrated autocorrelation time ---
    tau_int, _ = integrated_autocorrelation_time(I, max_lag=max_lag)

    return rho_hat, tau_int


# ---------------------------------------------------------------------------
# Kalman closed-loop spectral contraction
# ---------------------------------------------------------------------------

def kalman_closed_loop_contraction(
    F: np.ndarray,  # (N, N) state-transition matrix
    K: np.ndarray,  # (N, N) Kalman gain
    C: np.ndarray,  # (N, N) observation matrix (C = I in many formulations)
) -> float:
    """Spectral contraction of the Kalman closed-loop system.

    The closed-loop matrix is  A_cl = (I − K C) F.

    Returns σ_1(A_cl), the largest singular value (spectral norm), which
    bounds the rate at which filter errors contract over one step.

    Parameters
    ----------
    F : np.ndarray, shape (N, N)
        State-transition matrix.
    K : np.ndarray, shape (N, N)
        Kalman gain matrix.
    C : np.ndarray, shape (N, N)
        Observation matrix.

    Returns
    -------
    float
        σ_1(A_cl) ≥ 0.

    Raises
    ------
    ValueError
        If the matrix dimensions are inconsistent.
    """
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    C = np.asarray(C, dtype=float)
    N = F.shape[0]

    if F.shape != (N, N) or K.shape != (N, N) or C.shape != (N, N):
        raise ValueError(
            f"F, K, C must all be square ({N}×{N}), "
            f"got shapes {F.shape}, {K.shape}, {C.shape}."
        )

    A_cl = (np.eye(N) - K @ C) @ F
    singular_values = sla.svd(A_cl, compute_uv=False, check_finite=False)
    return float(singular_values[0])
