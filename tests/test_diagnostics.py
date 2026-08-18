import numpy as np
import sys
sys.path.insert(0, '/workspace/project')
from src.diagnostics import (
    bures_wasserstein_distance,
    matrix_sqrt_sym,
    integrated_autocorrelation_time,
    estimate_indicator_dependence,
)


def test_bures_distance_identical_distributions():
    N = 5
    m = np.zeros(N)
    S = np.eye(N) * 2.0
    dist = bures_wasserstein_distance(m, S, m, S)
    assert abs(dist) < 1e-5


def test_bures_distance_mean_shift():
    N = 5
    S = np.eye(N)
    m1 = np.zeros(N)
    m2 = np.ones(N)
    dist = bures_wasserstein_distance(m1, S, m2, S)
    # BW distance >= mean shift
    expected_lower = np.linalg.norm(m2 - m1)
    assert dist >= expected_lower - 1e-5


def test_bures_distance_positive():
    N = 4
    m1 = np.random.randn(N)
    m2 = np.random.randn(N)
    S1 = np.eye(N) + 0.1 * np.random.randn(N, N)
    S1 = S1 @ S1.T + 0.1 * np.eye(N)
    S2 = np.eye(N) * 2
    dist = bures_wasserstein_distance(m1, S1, m2, S2)
    assert dist >= 0


def test_matrix_sqrt_positive_definite():
    N = 5
    A = np.random.randn(N, N)
    S = A @ A.T + np.eye(N)
    S_half = matrix_sqrt_sym(S)
    S_reconstructed = S_half @ S_half
    assert np.allclose(S_reconstructed, S, atol=1e-5)


def test_matrix_sqrt_identity():
    N = 4
    S = np.eye(N) * 4.0
    S_half = matrix_sqrt_sym(S)
    assert np.allclose(S_half, np.eye(N) * 2.0, atol=1e-6)


def test_integrated_autocorrelation_time_iid():
    """For iid series, tau_int should be ~1."""
    np.random.seed(42)
    x = np.random.randn(1000)
    tau, ess = integrated_autocorrelation_time(x)
    # For iid, tau_int close to 1
    assert 0.5 < tau < 5.0
    assert ess > 100


def test_indicator_dependence_returns_valid_rate():
    np.random.seed(0)
    scores = np.abs(np.random.randn(500))
    qhat = np.median(scores)
    rho_gamma, tau_int = estimate_indicator_dependence(scores, qhat)
    assert 0 <= rho_gamma <= 1
    assert tau_int >= 1.0


def test_integrated_autocorrelation_ess_leq_T():
    x = np.random.randn(500)
    tau, ess = integrated_autocorrelation_time(x)
    assert ess <= len(x)
    assert ess > 0
