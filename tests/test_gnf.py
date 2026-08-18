import numpy as np
import torch
import sys
sys.path.insert(0, '/workspace/project')
from src.models.gnf import GNFModel, run_gnf_inference


def make_test_data(T=50, N=10):
    Y = np.random.randn(T, N).astype(np.float32)
    A = np.random.rand(N, N)
    A = (A + A.T) / 2
    np.fill_diagonal(A, 0)
    # Simple normalize
    D = np.diag(A.sum(1) + 1)
    A_plus_I = A + np.eye(N)
    D_tilde = np.diag((A + np.eye(N)).sum(1))
    D_tilde_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D_tilde)))
    A_norm = D_tilde_inv_sqrt @ A_plus_I @ D_tilde_inv_sqrt
    return Y, A_norm.astype(np.float32)


def test_gnf_forward_shape():
    N, h, r = 10, 16, 4
    T = 50
    Y, A_norm = make_test_data(T, N)
    model = GNFModel(N=N, h=h, r=r)
    mus, ds, Ls, h_final = run_gnf_inference(model, Y, A_norm)
    assert mus.shape == (T, N)
    assert ds.shape == (T, N)
    assert Ls.shape == (T, N, r)


def test_gnf_no_lookahead():
    """Prediction for Y_t must only depend on Y_{t-1} (no look-ahead)."""
    N, h, r = 5, 8, 2
    T = 30
    Y, A_norm = make_test_data(T, N)
    Y_modified = Y.copy()
    Y_modified[10:] += 100  # change future data
    model = GNFModel(N=N, h=h, r=r)
    mus, _, _, _ = run_gnf_inference(model, Y, A_norm)
    mus_mod, _, _, _ = run_gnf_inference(model, Y_modified, A_norm)
    # Predictions up to t=10 should be identical
    assert np.allclose(mus[:10], mus_mod[:10], atol=1e-5)


def test_gnf_diagonal_positive():
    N, h, r = 5, 8, 2
    T = 20
    Y, A_norm = make_test_data(T, N)
    model = GNFModel(N=N, h=h, r=r)
    _, ds, _, _ = run_gnf_inference(model, Y, A_norm)
    assert np.all(ds > 0)


def test_gnf_cov_positive_definite():
    N, h, r = 5, 8, 2
    T = 20
    Y, A_norm = make_test_data(T, N)
    model = GNFModel(N=N, h=h, r=r)
    _, ds, Ls, _ = run_gnf_inference(model, Y, A_norm)
    for t in range(T):
        d = ds[t]
        L = Ls[t]
        Sigma = np.diag(d) + L @ L.T
        eigvals = np.linalg.eigvalsh(Sigma)
        assert np.all(eigvals > 0), f"Covariance not PD at t={t}"


def test_gnf_woodbury_inverse_correctness():
    N, h, r = 5, 8, 2
    model = GNFModel(N=N, h=h, r=r)
    d = torch.ones(N) * 2.0
    L = torch.randn(N, r) * 0.1
    Sigma_inv_woodbury = model.woodbury_inverse(d, L).detach().numpy()
    Sigma = (torch.diag(d) + L @ L.T).detach().numpy()
    Sigma_inv_direct = np.linalg.inv(Sigma)
    assert np.allclose(Sigma_inv_woodbury, Sigma_inv_direct, atol=1e-4)


def test_gnf_logdet_correctness():
    N, h, r = 5, 8, 2
    model = GNFModel(N=N, h=h, r=r)
    d = torch.ones(N) * 2.0 + torch.rand(N) * 0.5
    L = torch.randn(N, r) * 0.1
    logdet_woodbury = model.log_det_diag_plus_lr(d, L).item()
    Sigma = (torch.diag(d) + L @ L.T).detach().numpy()
    logdet_direct = np.log(np.linalg.det(Sigma))
    assert abs(logdet_woodbury - logdet_direct) < 1e-3


def test_gnf_r0_is_diagonal():
    """With r=0, covariance must be exactly diagonal."""
    N, h, r = 5, 8, 0
    T = 20
    Y, A_norm = make_test_data(T, N)
    model = GNFModel(N=N, h=h, r=r)
    _, ds, Ls, _ = run_gnf_inference(model, Y, A_norm)
    assert Ls.shape == (T, N, 0)
