"""Synthetic GRSSF (Graph Recurrent State-Space Filter) data generator."""

import numpy as np
from scipy.linalg import eigh


def _normalize_adjacency(A: np.ndarray) -> np.ndarray:
    """D̃^{-½} (A + I) D̃^{-½} symmetric normalization."""
    N = A.shape[0]
    A_hat = A + np.eye(N)
    d = A_hat.sum(axis=1)
    d_inv_sqrt = np.where(d > 0, d ** -0.5, 0.0)
    D_inv_sqrt = np.diag(d_inv_sqrt)
    return D_inv_sqrt @ A_hat @ D_inv_sqrt


def make_random_graph_adjacency(N: int, seed: int) -> np.ndarray:
    """Build a random spatially-embedded graph with Gaussian kernel weights.

    Generates ``N`` sensor positions uniformly at random in [0, 1]^2,
    computes pairwise Euclidean distances, applies a Gaussian kernel
    W_{ij} = exp(-d_{ij}^2 / σ^2) with σ equal to the std of non-zero
    distances, thresholds entries below κ = 0.1 to zero, removes
    self-loops, and returns the symmetrically normalized adjacency matrix.

    Parameters
    ----------
    N : int
        Number of nodes (sensors).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray, shape (N, N)
        Symmetrically normalized adjacency matrix.
    """
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0.0, 1.0, size=(N, 2))

    # Pairwise Euclidean distances
    diff = positions[:, None, :] - positions[None, :, :]
    D = np.sqrt((diff ** 2).sum(axis=-1))

    # Gaussian kernel bandwidth = std of non-zero distances
    off_diag = D[D > 0]
    sigma = float(off_diag.std()) if len(off_diag) > 0 else 1.0
    if sigma < 1e-8:
        sigma = 1.0

    W = np.exp(-(D ** 2) / (sigma ** 2))
    np.fill_diagonal(W, 0.0)
    W[W < 0.1] = 0.0

    return _normalize_adjacency(W)


def get_track_params(track: str) -> dict:
    """Return noise and dynamics parameters for a synthetic track.

    Parameters
    ----------
    track : str
        One of ``'A'``, ``'B'``, ``'C'``, ``'D'``, ``'E'``.

    Returns
    -------
    dict
        Keys ``rho_scale`` (float), ``sigma_Q`` (float), ``sigma_R`` (float).

    Track summary
    -------------
    A – baseline: ρ=0.8, σ_Q=1, σ_R=1
    B – higher process noise: ρ=0.8, σ_Q=2, σ_R=1
    C – higher observation noise: ρ=0.8, σ_Q=1, σ_R=2
    D – slower dynamics: ρ=0.5, σ_Q=1, σ_R=1
    E – smoother dynamics, lower noise: ρ=0.9, σ_Q=0.5, σ_R=0.5
    """
    params = {
        "A": {"rho_scale": 0.8, "sigma_Q": 1.0, "sigma_R": 1.0},
        "B": {"rho_scale": 0.8, "sigma_Q": 2.0, "sigma_R": 1.0},
        "C": {"rho_scale": 0.8, "sigma_Q": 1.0, "sigma_R": 2.0},
        "D": {"rho_scale": 0.5, "sigma_Q": 1.0, "sigma_R": 1.0},
        "E": {"rho_scale": 0.9, "sigma_Q": 0.5, "sigma_R": 0.5},
    }
    if track not in params:
        raise ValueError(f"Unknown track {track!r}. Choose from {list(params)}.")
    return params[track]


def generate_grssf_sequence(
    N: int,
    T: int,
    track: str,
    seed: int,
    rho_scale: float = 0.8,
) -> dict:
    """Generate a synthetic GRSSF observation sequence.

    The data-generating process (DGP) is a linear Gaussian state-space model
    on a random graph:

    .. code-block:: text

        X_t = F X_{t-1} + ε_Q,   ε_Q ~ N(0, σ_Q² I_N)
        Y_t = C X_t   + ε_R,     ε_R ~ N(0, σ_R² I_N)

    with C = I_N and transition matrix

    .. code-block:: text

        F = ρ_scale * Ã / λ_max(Ã)

    where Ã is the symmetrically normalized adjacency of a random graph and
    λ_max is its largest eigenvalue.  Dividing by λ_max keeps the spectral
    radius of F at exactly ``rho_scale``, ensuring the process is stable for
    ρ_scale < 1.

    Track-specific parameters override the ``rho_scale`` argument.

    Parameters
    ----------
    N : int
        Number of nodes.
    T : int
        Sequence length (number of time steps).
    track : str
        One of ``'A'``–``'E'``.  Sets (ρ_scale, σ_Q, σ_R) via
        :func:`get_track_params`.
    seed : int
        Master random seed.  Graph generation uses ``seed``; state-space
        noise uses ``seed + 1`` so the two are independent.
    rho_scale : float
        Fallback ρ_scale if not overridden by track params (default 0.8).
        In practice the track always overrides this.

    Returns
    -------
    dict with keys:

    * ``observations`` – ``(T, N)`` float64 array Y_{1:T}.
    * ``states`` – ``(T, N)`` float64 array X_{1:T}.
    * ``adj`` – ``(N, N)`` normalized graph adjacency Ã.
    * ``F`` – ``(N, N)`` transition matrix.
    * ``sigma_Q`` – process noise std.
    * ``sigma_R`` – observation noise std.
    * ``rho_scale`` – effective spectral radius of F.
    * ``track`` – track identifier string.
    """
    p = get_track_params(track)
    rho_scale = p["rho_scale"]
    sigma_Q = p["sigma_Q"]
    sigma_R = p["sigma_R"]

    # Build random graph adjacency (seed controls graph structure)
    adj = make_random_graph_adjacency(N, seed=seed)

    # Compute largest eigenvalue of symmetric adj
    eigvals = eigh(adj, eigvals_only=True)
    lambda_max = float(eigvals.max())
    if lambda_max < 1e-8:
        lambda_max = 1.0

    F = rho_scale * adj / lambda_max

    # State-space simulation (separate seed for noise)
    rng = np.random.default_rng(seed + 1)

    X = np.zeros((T, N), dtype=np.float64)
    Y = np.zeros((T, N), dtype=np.float64)

    # Initial state ~ N(0, sigma_Q^2 I)
    X_prev = rng.standard_normal(N) * sigma_Q

    for t in range(T):
        eps_Q = rng.standard_normal(N) * sigma_Q
        X_t = F @ X_prev + eps_Q

        eps_R = rng.standard_normal(N) * sigma_R
        Y_t = X_t + eps_R

        X[t] = X_t
        Y[t] = Y_t
        X_prev = X_t

    return {
        "observations": Y,
        "states": X,
        "adj": adj,
        "F": F,
        "sigma_Q": sigma_Q,
        "sigma_R": sigma_R,
        "rho_scale": rho_scale,
        "track": track,
    }
