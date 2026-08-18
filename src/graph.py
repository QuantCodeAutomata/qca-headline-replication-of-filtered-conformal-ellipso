"""Graph-theoretic utilities used by models and preprocessing."""

import numpy as np
from scipy.linalg import eigh, svd


def normalize_adjacency(A: np.ndarray) -> np.ndarray:
    """Symmetrically normalize an adjacency matrix with added self-loops.

    Computes D̃^{-½} (A + I_N) D̃^{-½} where D̃ = diag(row-sums of A + I_N).

    Parameters
    ----------
    A : np.ndarray, shape (N, N)
        Adjacency matrix without self-loops.

    Returns
    -------
    np.ndarray, shape (N, N)
        Symmetrically normalized adjacency.
    """
    N = A.shape[0]
    A_hat = A + np.eye(N)
    d = A_hat.sum(axis=1)
    d_inv_sqrt = np.where(d > 0, d ** -0.5, 0.0)
    D_inv_sqrt = np.diag(d_inv_sqrt)
    return D_inv_sqrt @ A_hat @ D_inv_sqrt


def top_singular_value(M: np.ndarray) -> float:
    """Compute the largest singular value of matrix M.

    Uses a full SVD via :func:`scipy.linalg.svd`.

    Parameters
    ----------
    M : np.ndarray, shape (m, n)
        Input matrix.

    Returns
    -------
    float
        Largest singular value σ_1(M).
    """
    singular_values = svd(M, compute_uv=False, check_finite=False)
    return float(singular_values[0])


def spectral_norm(M: np.ndarray) -> float:
    """Spectral norm of a matrix (maximum singular value).

    Alias for :func:`top_singular_value`.

    Parameters
    ----------
    M : np.ndarray, shape (m, n)
        Input matrix.

    Returns
    -------
    float
        ‖M‖_2 = σ_max(M).
    """
    return top_singular_value(M)


def compute_lambda_max(A: np.ndarray) -> float:
    """Compute the largest eigenvalue of a symmetric matrix A.

    Uses :func:`scipy.linalg.eigh` which exploits symmetry and is more
    numerically stable than :func:`scipy.linalg.eig` for symmetric inputs.

    Parameters
    ----------
    A : np.ndarray, shape (N, N)
        Symmetric real matrix.

    Returns
    -------
    float
        Largest eigenvalue λ_max(A).
    """
    eigvals = eigh(A, eigvals_only=True)
    return float(eigvals.max())
