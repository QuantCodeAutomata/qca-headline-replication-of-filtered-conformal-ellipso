"""Evaluation metrics for filtered conformal ellipsoids.

Mathematical primitives shared across calibration and diagnostics:
Woodbury-based Mahalanobis distance, log-determinant via the matrix
determinant lemma, covariance trace, unit-ball log-volume, and result
aggregation over random seeds.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def log_unit_ball_volume(N: int) -> float:
    """Log-volume of the N-dimensional unit ball.

    log(κ_N) = log(π^{N/2} / Γ(N/2 + 1))
             = (N/2) log(π) − log Γ(N/2 + 1)

    Uses :func:`scipy.special.gammaln` for numerical stability.

    Parameters
    ----------
    N : int
        Dimension (must be ≥ 1).

    Returns
    -------
    float
        log κ_N.
    """
    if N < 1:
        raise ValueError(f"Dimension N must be >= 1, got {N}.")
    return float((N / 2) * np.log(np.pi) - gammaln(N / 2 + 1))


# ---------------------------------------------------------------------------
# Low-rank-plus-diagonal covariance algebra
# ---------------------------------------------------------------------------

def woodbury_mahalanobis(
    r: np.ndarray,  # (N,) residual
    d: np.ndarray,  # (N,) diagonal
    L: np.ndarray,  # (N, k) low-rank factor
) -> float:
    """Squared Mahalanobis distance via the Woodbury matrix identity.

    Computes r^T (D + L L^T)^{-1} r efficiently without forming the full
    inverse.

    By Woodbury:
        (D + L L^T)^{-1} = D^{-1} − D^{-1} L (I_k + L^T D^{-1} L)^{-1} L^T D^{-1}

    So:
        r^T Σ^{-1} r = r^T D^{-1} r − u^T (I + L^T D^{-1} L)^{-1} u
    where u = L^T D^{-1} r.

    Parameters
    ----------
    r : np.ndarray, shape (N,)
        Residual vector y − μ.
    d : np.ndarray, shape (N,)
        Positive diagonal entries of D.
    L : np.ndarray, shape (N, k)
        Low-rank factor; k = 0 reduces to pure diagonal case.

    Returns
    -------
    float
        r^T (D + L L^T)^{-1} r ≥ 0.
    """
    k = L.shape[1]
    d_inv_r = r / d                    # D^{-1} r,  shape (N,)
    base = float(np.dot(r, d_inv_r))   # r^T D^{-1} r

    if k == 0:
        return base

    D_inv_L = L / d[:, np.newaxis]    # (N, k)
    M = np.eye(k) + L.T @ D_inv_L     # (k, k)  I + L^T D^{-1} L
    u = L.T @ d_inv_r                  # (k,)    L^T D^{-1} r

    try:
        correction = float(u @ np.linalg.solve(M, u))
    except np.linalg.LinAlgError:
        correction = float(u @ np.linalg.lstsq(M, u, rcond=None)[0])

    return max(0.0, base - correction)


def log_det_diag_plus_lr(
    d: np.ndarray,  # (N,)
    L: np.ndarray,  # (N, k)
) -> float:
    """Log-determinant of D + L L^T via the matrix determinant lemma.

    log det(D + L L^T) = Σ_i log d_i + log det(I_k + L^T D^{-1} L)

    Parameters
    ----------
    d : np.ndarray, shape (N,)
        Positive diagonal entries of D.
    L : np.ndarray, shape (N, k)
        Low-rank factor; k = 0 reduces to pure diagonal case.

    Returns
    -------
    float
        log det(D + L L^T).
    """
    k = L.shape[1]
    log_det_D = float(np.sum(np.log(d)))

    if k == 0:
        return log_det_D

    D_inv_L = L / d[:, np.newaxis]    # (N, k)
    M = np.eye(k) + L.T @ D_inv_L     # (k, k)
    sign, log_det_M = np.linalg.slogdet(M)

    if sign <= 0:
        # Numerically degenerate; fall back to a floor of 0 for the small block
        log_det_M = 0.0

    return log_det_D + float(log_det_M)


def compute_trace_cov(d: np.ndarray, L: np.ndarray) -> float:
    """Trace of D + L L^T.

    trace(D + L L^T) = Σ d_i + ‖L‖_F^2

    Parameters
    ----------
    d : np.ndarray, shape (N,)
        Diagonal entries.
    L : np.ndarray, shape (N, k)
        Low-rank factor.

    Returns
    -------
    float
        trace(Σ).
    """
    return float(np.sum(d) + np.sum(L ** 2))


# ---------------------------------------------------------------------------
# Coverage checks
# ---------------------------------------------------------------------------

def at_target_coverage(
    coverage: float,
    alpha: float = 0.1,
    tol: float = 0.005,
) -> bool:
    """Check whether empirical joint coverage meets the target rate.

    Returns True iff coverage ≥ 1 − α − tol.
    For α = 0.1 and tol = 0.005 the threshold is 0.895.

    Parameters
    ----------
    coverage : float
        Empirical coverage fraction in [0, 1].
    alpha : float
        Target miscoverage level (default 0.1).
    tol : float
        Slack tolerance (default 0.005).

    Returns
    -------
    bool
    """
    return bool(coverage >= (1.0 - alpha - tol))


# ---------------------------------------------------------------------------
# Result aggregation
# ---------------------------------------------------------------------------

def aggregate_results(results_list: list[dict]) -> dict:
    """Aggregate per-seed result dictionaries.

    Computes the mean and standard deviation of ``coverage``, ``width``,
    and ``log_volume`` across seeds.

    Parameters
    ----------
    results_list : list of dict
        Each dict must contain keys ``'coverage'``, ``'width'``,
        ``'log_volume'`` with scalar float values.

    Returns
    -------
    dict
        Keys ``'{metric}_mean'`` and ``'{metric}_std'`` for each metric.

    Raises
    ------
    ValueError
        If ``results_list`` is empty or missing required keys.
    """
    if not results_list:
        raise ValueError("results_list is empty.")

    metrics = ("coverage", "width", "log_volume")
    agg: dict[str, float] = {}

    for key in metrics:
        missing = [i for i, r in enumerate(results_list) if key not in r]
        if missing:
            raise ValueError(
                f"Key '{key}' missing from result(s) at index {missing}."
            )
        vals = np.array([r[key] for r in results_list], dtype=float)
        agg[f"{key}_mean"] = float(np.mean(vals))
        agg[f"{key}_std"] = float(np.std(vals, ddof=0))

    return agg
