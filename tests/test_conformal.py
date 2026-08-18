import numpy as np
import sys
sys.path.insert(0, '/workspace/project')
from src.conformal import (
    compute_mahalanobis_scores,
    conformal_quantile,
    evaluate_ellipsoid_coverage,
    compute_width_surrogate,
    compute_normalized_log_volume,
    ACIWrapper,
)


def test_conformal_quantile_basic():
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    q = conformal_quantile(scores, alpha=0.1)
    assert q >= 0


def test_conformal_quantile_alpha_0():
    scores = np.arange(100, dtype=float)
    q = conformal_quantile(scores, alpha=0.0)
    assert q >= scores.max() - 1e-6


def test_conformal_quantile_alpha_1():
    scores = np.arange(100, dtype=float) + 1
    q = conformal_quantile(scores, alpha=1.0)
    assert q >= 0


def test_mahalanobis_scores_positive():
    T, N, r = 100, 5, 2
    Y = np.random.randn(T, N)
    mus = np.random.randn(T, N)
    ds = np.ones((T, N)) * 2.0
    Ls = np.random.randn(T, N, r) * 0.1
    scores = compute_mahalanobis_scores(Y, mus, ds, Ls, warmup=10)
    assert len(scores) == T - 10
    assert np.all(scores >= 0)


def test_mahalanobis_scores_zero_residual():
    T, N, r = 100, 5, 2
    Y = np.random.randn(T, N)
    mus = Y.copy()  # perfect prediction
    ds = np.ones((T, N))
    Ls = np.zeros((T, N, r))
    scores = compute_mahalanobis_scores(Y, mus, ds, Ls, warmup=0)
    assert np.allclose(scores, 0, atol=1e-6)


def test_ellipsoid_coverage_fraction_range():
    T, N, r = 200, 5, 2
    Y = np.random.randn(T, N)
    mus = np.zeros((T, N))
    ds = np.ones((T, N)) * 100  # large variance -> all inside
    Ls = np.zeros((T, N, r))
    coverage = evaluate_ellipsoid_coverage(Y, mus, ds, Ls, qhat=1000.0)
    assert 0.0 <= coverage.mean() <= 1.0


def test_coverage_all_inside_large_qhat():
    T, N, r = 50, 5, 0
    Y = np.random.randn(T, N)
    mus = Y.copy()
    ds = np.ones((T, N))
    Ls = np.zeros((T, N, r))
    coverage = evaluate_ellipsoid_coverage(Y, mus, ds, Ls, qhat=1e10)
    assert coverage.mean() == 1.0


def test_aci_wrapper_alpha_increases_on_miss():
    aci = ACIWrapper(alpha=0.1, gamma=0.005)
    aci.update(missed=True)
    assert aci.alpha_t > 0.1


def test_aci_wrapper_alpha_decreases_on_hit():
    aci = ACIWrapper(alpha=0.1, gamma=0.005)
    aci.update(missed=False)
    assert aci.alpha_t < 0.1


def test_width_surrogate_positive():
    T, N, r = 50, 5, 2
    ds = np.ones((T, N))
    Ls = np.random.randn(T, N, r) * 0.1
    width = compute_width_surrogate(ds, Ls, qhat=1.0, N=N)
    assert width > 0


def test_log_volume_finite():
    T, N, r = 50, 5, 2
    ds = np.ones((T, N))
    Ls = np.random.randn(T, N, r) * 0.1
    vol = compute_normalized_log_volume(ds, Ls, qhat=1.0, N=N)
    assert np.isfinite(vol)
