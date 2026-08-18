import numpy as np
import sys
sys.path.insert(0, '/workspace/project')
from src.metrics import (
    log_unit_ball_volume,
    woodbury_mahalanobis,
    log_det_diag_plus_lr,
    compute_trace_cov,
    at_target_coverage,
    aggregate_results,
)


def test_log_unit_ball_volume_N1():
    """For N=1, ball is interval [-1,1], volume = 2, log(2) ~ 0.693"""
    vol = log_unit_ball_volume(1)
    assert abs(vol - np.log(2.0)) < 1e-5


def test_log_unit_ball_volume_N2():
    """For N=2, ball is unit disk, volume = pi"""
    vol = log_unit_ball_volume(2)
    assert abs(vol - np.log(np.pi)) < 1e-5


def test_woodbury_mahalanobis_diagonal_only():
    """With L=0, should reduce to simple diagonal case."""
    N = 5
    r = np.ones(N)  # residual
    d = np.ones(N) * 2.0
    L = np.zeros((N, 0))
    mah = woodbury_mahalanobis(r, d, L)
    expected = (r ** 2 / d).sum()
    assert abs(mah - expected) < 1e-6


def test_woodbury_mahalanobis_positive():
    N, k = 5, 2
    r = np.random.randn(N)
    d = np.ones(N) * 3.0
    L = np.random.randn(N, k) * 0.1
    mah = woodbury_mahalanobis(r, d, L)
    assert mah >= 0


def test_log_det_diagonal_only():
    N = 5
    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    L = np.zeros((N, 0))
    logdet = log_det_diag_plus_lr(d, L)
    expected = np.sum(np.log(d))
    assert abs(logdet - expected) < 1e-6


def test_log_det_matches_direct():
    N, k = 5, 2
    d = np.ones(N) * 2.0 + np.random.rand(N)
    L = np.random.randn(N, k) * 0.3
    logdet_woodbury = log_det_diag_plus_lr(d, L)
    Sigma = np.diag(d) + L @ L.T
    logdet_direct = np.log(np.linalg.det(Sigma))
    assert abs(logdet_woodbury - logdet_direct) < 1e-4


def test_compute_trace_cov():
    N, k = 5, 2
    d = np.ones(N) * 3.0
    L = np.ones((N, k))
    trace = compute_trace_cov(d, L)
    Sigma = np.diag(d) + L @ L.T
    expected = np.trace(Sigma)
    assert abs(trace - expected) < 1e-6


def test_at_target_coverage_true():
    assert at_target_coverage(0.90, alpha=0.1) == True
    assert at_target_coverage(0.895, alpha=0.1) == True


def test_at_target_coverage_false():
    assert at_target_coverage(0.88, alpha=0.1) == False


def test_aggregate_results():
    results = [
        {'coverage': 0.90, 'width': 3.0, 'log_volume': 1.2},
        {'coverage': 0.92, 'width': 3.2, 'log_volume': 1.3},
    ]
    agg = aggregate_results(results)
    assert abs(agg['coverage_mean'] - 0.91) < 1e-6
    assert 'coverage_std' in agg
    assert 'width_mean' in agg
