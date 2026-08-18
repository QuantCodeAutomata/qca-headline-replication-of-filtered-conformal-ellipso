"""Split conformal calibration for ellipsoidal prediction sets.

Implements squared-Mahalanobis nonconformity scores, the conformal quantile
order statistic, ellipsoid coverage indicators, set-size metrics (width and
normalized log-volume), and an Adaptive Conformal Inference (ACI) wrapper.

All covariances are low-rank-plus-diagonal:  Σ = D + L L^T.
The Woodbury identity and matrix determinant lemma are used throughout for
O(N k^2) rather than O(N^3) cost.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from src.metrics import (
    woodbury_mahalanobis,
    log_det_diag_plus_lr,
    compute_trace_cov,
    log_unit_ball_volume,
)


# ---------------------------------------------------------------------------
# Nonconformity scores
# ---------------------------------------------------------------------------

def compute_mahalanobis_scores(
    Y: np.ndarray,     # (T, N) observations
    mus: np.ndarray,   # (T, N) predicted means
    ds: np.ndarray,    # (T, N) diagonal variances
    Ls: np.ndarray,    # (T, N, r) low-rank factors
    warmup: int = 50,
) -> np.ndarray:
    """Squared Mahalanobis nonconformity scores for a sequence.

    For each time step t:

        R_t = (y_t − μ_t)^T Σ_t^{-1} (y_t − μ_t)

    where Σ_t = diag(d_t) + L_t L_t^T.  The inverse is applied via the
    Woodbury identity for efficiency.

    The first ``warmup`` scores are discarded (they correspond to the
    hidden-state initialisation transient).

    Parameters
    ----------
    Y : np.ndarray, shape (T, N)
        Observed sequence.
    mus : np.ndarray, shape (T, N)
        Predicted means from the GNF.
    ds : np.ndarray, shape (T, N)
        Positive diagonal variance entries.
    Ls : np.ndarray, shape (T, N, r)
        Low-rank factors; r = 0 gives a diagonal-only covariance.
    warmup : int
        Number of initial time steps to discard (default 50).

    Returns
    -------
    np.ndarray, shape (T − warmup,)
        Non-negative squared Mahalanobis scores after the warmup period.

    Raises
    ------
    ValueError
        If warmup >= T or array shapes are inconsistent.
    """
    T, N = Y.shape
    if warmup >= T:
        raise ValueError(
            f"warmup ({warmup}) must be strictly less than T ({T})."
        )
    if mus.shape != (T, N) or ds.shape != (T, N):
        raise ValueError("Y, mus, and ds must all have shape (T, N).")
    if Ls.ndim != 3 or Ls.shape[:2] != (T, N):
        raise ValueError("Ls must have shape (T, N, r).")

    scores = np.empty(T)
    for t in range(T):
        r = Y[t] - mus[t]
        scores[t] = woodbury_mahalanobis(r, ds[t], Ls[t])

    return scores[warmup:]


def compute_mahalanobis_scores_full_cov(
    Y: np.ndarray,       # (T, N)
    mus: np.ndarray,     # (T, N)
    Sigmas: np.ndarray,  # (T, N, N) full covariance matrices
    warmup: int = 50,
) -> np.ndarray:
    """Squared Mahalanobis scores using dense covariance matrices.

    For each t:  R_t = (y_t − μ_t)^T Σ_t^{-1} (y_t − μ_t).
    Uses :func:`numpy.linalg.solve` for the linear system rather than
    forming the explicit inverse.

    Parameters
    ----------
    Y : np.ndarray, shape (T, N)
        Observed sequence.
    mus : np.ndarray, shape (T, N)
        Predicted means.
    Sigmas : np.ndarray, shape (T, N, N)
        Full positive-definite covariance matrices.
    warmup : int
        Number of initial steps to discard (default 50).

    Returns
    -------
    np.ndarray, shape (T − warmup,)
        Non-negative squared Mahalanobis scores after warmup.

    Raises
    ------
    ValueError
        If shapes are inconsistent or warmup >= T.
    """
    T, N = Y.shape
    if warmup >= T:
        raise ValueError(
            f"warmup ({warmup}) must be strictly less than T ({T})."
        )
    if mus.shape != (T, N):
        raise ValueError("mus must have shape (T, N).")
    if Sigmas.shape != (T, N, N):
        raise ValueError("Sigmas must have shape (T, N, N).")

    scores = np.empty(T)
    for t in range(T):
        res = Y[t] - mus[t]
        try:
            v = np.linalg.solve(Sigmas[t], res)
        except np.linalg.LinAlgError:
            v = np.linalg.lstsq(Sigmas[t], res, rcond=None)[0]
        scores[t] = max(0.0, float(np.dot(res, v)))

    return scores[warmup:]


# ---------------------------------------------------------------------------
# Conformal quantile
# ---------------------------------------------------------------------------

def conformal_quantile(scores: np.ndarray, alpha: float = 0.1) -> float:
    """Conformal threshold q̂_{1−α}.

    Implements the standard split-conformal order statistic:

        q̂ = R_{(⌈(m+1)(1−α)⌉)}

    where m = len(scores) and R_{(·)} denotes the sorted sequence.
    The index is clamped to [1, m] so that α = 0 returns the maximum and
    α = 1 returns the minimum score rather than ±∞.

    Parameters
    ----------
    scores : np.ndarray, shape (m,)
        Calibration nonconformity scores (e.g., squared Mahalanobis values).
    alpha : float
        Miscoverage level in [0, 1] (default 0.1).

    Returns
    -------
    float
        Conformal threshold q̂.

    Raises
    ------
    ValueError
        If scores is empty or alpha is outside [0, 1].
    """
    m = len(scores)
    if m == 0:
        raise ValueError("scores array must be non-empty.")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")

    idx = int(np.ceil((m + 1) * (1.0 - alpha)))
    idx = max(1, min(idx, m))          # clamp to valid range
    return float(np.sort(scores)[idx - 1])


# ---------------------------------------------------------------------------
# Coverage evaluation
# ---------------------------------------------------------------------------

def evaluate_ellipsoid_coverage(
    Y: np.ndarray,    # (T, N) test observations
    mus: np.ndarray,  # (T, N) predicted means
    ds: np.ndarray,   # (T, N) diagonal variances
    Ls: np.ndarray,   # (T, N, r) low-rank factors
    qhat: float,      # conformal threshold
) -> np.ndarray:
    """Per-step coverage indicators for ellipsoidal prediction sets.

    Y_t ∈ Ĉ_α  iff  R_t = (y_t − μ_t)^T Σ_t^{-1} (y_t − μ_t) ≤ q̂.

    Parameters
    ----------
    Y : np.ndarray, shape (T, N)
        Test observations.
    mus : np.ndarray, shape (T, N)
        Predicted means.
    ds : np.ndarray, shape (T, N)
        Positive diagonal variance entries.
    Ls : np.ndarray, shape (T, N, r)
        Low-rank factors.
    qhat : float
        Conformal threshold from :func:`conformal_quantile`.

    Returns
    -------
    np.ndarray, shape (T,), dtype float
        Binary indicators: 1.0 if Y_t inside the ellipsoid, 0.0 otherwise.
    """
    T, N = Y.shape
    indicators = np.empty(T, dtype=float)
    for t in range(T):
        r = Y[t] - mus[t]
        score = woodbury_mahalanobis(r, ds[t], Ls[t])
        indicators[t] = 1.0 if score <= qhat else 0.0
    return indicators


# ---------------------------------------------------------------------------
# Set-size metrics
# ---------------------------------------------------------------------------

def compute_width_surrogate(
    ds: np.ndarray,  # (T, N) diagonal variances
    Ls: np.ndarray,  # (T, N, r) low-rank factors
    qhat: float,     # conformal threshold
    N: int,
) -> float:
    """Mean normalised width of the conformal ellipsoids.

    Width = mean_t [ √q̂ · √(trace Σ_t) / √N ]

    This is proportional to the average radius of the ellipsoid, normalised
    by √N to be comparable across dimensions.

    Parameters
    ----------
    ds : np.ndarray, shape (T, N)
        Diagonal variance entries.
    Ls : np.ndarray, shape (T, N, r)
        Low-rank factors.
    qhat : float
        Conformal threshold (must be ≥ 0).
    N : int
        Ambient dimension.

    Returns
    -------
    float
        Mean normalised width > 0.
    """
    if qhat < 0:
        raise ValueError(f"qhat must be >= 0, got {qhat}.")
    T = ds.shape[0]
    scale = np.sqrt(qhat) / np.sqrt(N)
    widths = np.empty(T)
    for t in range(T):
        widths[t] = scale * np.sqrt(compute_trace_cov(ds[t], Ls[t]))
    return float(np.mean(widths))


def compute_normalized_log_volume(
    ds: np.ndarray,  # (T, N) diagonal variances
    Ls: np.ndarray,  # (T, N, r) low-rank factors
    qhat: float,     # conformal threshold
    N: int,
) -> float:
    """Mean normalised log-volume of the conformal ellipsoids.

    The N-dimensional ellipsoid {x : x^T Σ^{-1} x ≤ q̂} has volume

        κ_N · (√q̂)^N · (det Σ)^{1/2}

    where κ_N = π^{N/2}/Γ(N/2+1) is the unit-ball volume.

    Normalised log-volume per step:

        (1/N) log κ_N + log ŝ + (1/2N) log det Σ_t

    with ŝ = √q̂.  The log-det is computed via the matrix determinant lemma.

    Parameters
    ----------
    ds : np.ndarray, shape (T, N)
        Diagonal variance entries.
    Ls : np.ndarray, shape (T, N, r)
        Low-rank factors.
    qhat : float
        Conformal threshold (must be > 0 for a finite log-volume).
    N : int
        Ambient dimension.

    Returns
    -------
    float
        Mean normalised log-volume (scalar, can be negative).
    """
    if qhat <= 0:
        raise ValueError(f"qhat must be > 0 for log-volume, got {qhat}.")

    log_kappa = log_unit_ball_volume(N)
    log_shat = 0.5 * np.log(qhat)        # log(√q̂)
    T = ds.shape[0]
    log_vols = np.empty(T)
    for t in range(T):
        log_det_t = log_det_diag_plus_lr(ds[t], Ls[t])
        log_vols[t] = (log_kappa / N) + log_shat + (log_det_t / (2 * N))
    return float(np.mean(log_vols))


# ---------------------------------------------------------------------------
# Composite metric helper
# ---------------------------------------------------------------------------

def compute_metrics(
    Y_test: np.ndarray,
    mus: np.ndarray,
    ds: np.ndarray,
    Ls: np.ndarray,
    qhat: float,
) -> dict:
    """Compute all evaluation metrics in a single call.

    Parameters
    ----------
    Y_test : np.ndarray, shape (T, N)
        Test observations.
    mus : np.ndarray, shape (T, N)
        Predicted means.
    ds : np.ndarray, shape (T, N)
        Diagonal variance entries.
    Ls : np.ndarray, shape (T, N, r)
        Low-rank factors.
    qhat : float
        Conformal threshold.

    Returns
    -------
    dict with keys:
        ``'coverage'`` – empirical marginal coverage in [0, 1]
        ``'width'``    – mean normalised width
        ``'log_volume'`` – mean normalised log-volume
    """
    N = Y_test.shape[1]
    coverage_vec = evaluate_ellipsoid_coverage(Y_test, mus, ds, Ls, qhat)
    return {
        "coverage": float(coverage_vec.mean()),
        "width": compute_width_surrogate(ds, Ls, qhat, N),
        "log_volume": compute_normalized_log_volume(ds, Ls, qhat, N),
    }


# ---------------------------------------------------------------------------
# Adaptive Conformal Inference
# ---------------------------------------------------------------------------

class ACIWrapper:
    """Adaptive Conformal Inference (ACI) wrapper.

    Tracks a time-varying miscoverage level α_t that adapts online based on
    observed coverage errors.  The update rule

        α_{t+1} = α_t + γ (𝟙{miss_t} − α)

    increases α_t when a miss occurs (so the next threshold rises, widening
    the ellipsoid) and decreases α_t on a hit.

    Parameters
    ----------
    alpha : float
        Target miscoverage level (default 0.1).
    gamma : float
        Step size for the online update (default 0.005).

    Attributes
    ----------
    alpha_t : float
        Current adapted miscoverage level.
    """

    def __init__(self, alpha: float = 0.1, gamma: float = 0.005) -> None:
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
        if gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {gamma}.")
        self.alpha = alpha
        self.gamma = gamma
        self.alpha_t = alpha

    def update(self, missed: bool) -> None:
        """Update α_t after observing the coverage outcome at step t.

        α_{t+1} = α_t + γ (𝟙{missed} − α)

        Parameters
        ----------
        missed : bool
            True if Y_t was NOT covered by the ellipsoid at step t.
        """
        self.alpha_t += self.gamma * (float(missed) - self.alpha)

    def get_threshold(self, cal_scores: np.ndarray) -> float:
        """Return the conformal threshold at the current α_t.

        Parameters
        ----------
        cal_scores : np.ndarray, shape (m,)
            Calibration nonconformity scores.

        Returns
        -------
        float
            Conformal threshold q̂_{1−α_t}.
        """
        # Clamp alpha_t to (0, 1) before querying the quantile
        alpha_eff = float(np.clip(self.alpha_t, 1e-6, 1.0 - 1e-6))
        return conformal_quantile(cal_scores, alpha_eff)
