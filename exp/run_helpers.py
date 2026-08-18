"""Shared helper functions for all experiments.

Provides:
- Synthetic dataset generation (fallback when real data unavailable)
- Per-seed method runners for GNF, baselines, and ACI
- Result aggregation utilities
"""

from __future__ import annotations

import os
import sys
import numpy as np
import torch
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.gnf import GNFModel, train_gnf, run_gnf_inference
from src.models.baselines import (
    DiagGRU, GCNRank0, KalmanFCP, StaticCGIF,
    train_diag_gru, train_gcn_rank0,
)
from src.conformal import (
    compute_mahalanobis_scores,
    compute_mahalanobis_scores_full_cov,
    conformal_quantile,
    compute_metrics,
    ACIWrapper,
)
from data.synthetic import generate_grssf_sequence
from data.preprocessing import (
    normalize_adjacency,
    build_gaussian_kernel_adjacency,
    chronological_split,
)

ALPHA = 0.1
WARMUP = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Synthetic fallback dataset
# ---------------------------------------------------------------------------

def make_synthetic_dataset(
    N: int = 20,
    T: int = 4000,
    seed: int = 0,
    track: str = "A",
) -> dict:
    """Generate a synthetic GRSSF dataset matching the real-data interface.

    Used when METR-LA / PEMS-BAY raw files are unavailable.

    Parameters
    ----------
    N : int  Number of sensors / nodes.
    T : int  Total sequence length.
    seed : int  Random seed.
    track : str  GRSSF track label.

    Returns
    -------
    dict  Same format as ``preprocess_dataset``:
        data_splits, adj, selected_sensors, means, stds, split_indices.
    """
    out = generate_grssf_sequence(N=N, T=T, track=track, seed=seed)
    Y = out["observations"].astype(np.float64)    # (T, N)
    adj = out["adj"].astype(np.float64)

    splits = chronological_split(T)
    ts, te = splits["train"]
    train_block = Y[ts:te]
    means = train_block.mean(axis=0)
    stds = train_block.std(axis=0)
    stds[stds < 1e-8] = 1.0

    Y_norm = (Y - means) / stds

    data_splits = {k: Y_norm[s:e] for k, (s, e) in splits.items()}

    return {
        "data_splits": data_splits,
        "adj": adj,
        "selected_sensors": np.arange(N),
        "means": means,
        "stds": stds,
        "split_indices": splits,
    }


# ---------------------------------------------------------------------------
# Per-seed runners
# ---------------------------------------------------------------------------

def run_gnf_seed(
    dataset: dict,
    seed: int,
    alpha: float = ALPHA,
    warmup: int = WARMUP,
    n_epochs: int = 60,
    rank: int = 4,
    h: int = 32,
    device: str = DEVICE,
) -> dict:
    """Train GNF, calibrate, evaluate. Returns metric dict."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    Y_train = dataset["data_splits"]["train"].astype(np.float32)
    Y_cal = dataset["data_splits"]["cal"].astype(np.float32)
    Y_test = dataset["data_splits"]["test"].astype(np.float32)
    adj = dataset["adj"].astype(np.float32)
    N = Y_train.shape[1]

    model = GNFModel(N=N, h=h, r=rank, eps_d=1e-4)
    model = train_gnf(
        model, Y_train, adj,
        n_epochs=n_epochs, lr=1e-3, batch_size=64,
        bptt=24, grad_clip=5.0, device=device, seed=seed,
    )
    model.eval()

    # Calibration (reset h=0)
    mus_cal, ds_cal, Ls_cal, h_end = run_gnf_inference(model, Y_cal, adj, device=device)
    scores = compute_mahalanobis_scores(Y_cal, mus_cal, ds_cal, Ls_cal, warmup=warmup)
    qhat = conformal_quantile(scores, alpha)

    # Test (continue from end of cal)
    mus_test, ds_test, Ls_test, _ = run_gnf_inference(model, Y_test, adj, h_init=h_end, device=device)
    metrics = compute_metrics(Y_test, mus_test, ds_test, Ls_test, qhat)
    metrics["qhat"] = float(qhat)
    return metrics


def run_gnf_aci_seed(
    dataset: dict,
    seed: int,
    alpha: float = ALPHA,
    warmup: int = WARMUP,
    gamma: float = 0.005,
    n_epochs: int = 60,
    rank: int = 4,
    h: int = 32,
    device: str = DEVICE,
) -> dict:
    """Train GNF and wrap with Adaptive Conformal Inference."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    Y_train = dataset["data_splits"]["train"].astype(np.float32)
    Y_cal = dataset["data_splits"]["cal"].astype(np.float32)
    Y_test = dataset["data_splits"]["test"].astype(np.float32)
    adj = dataset["adj"].astype(np.float32)
    N = Y_train.shape[1]

    model = GNFModel(N=N, h=h, r=rank, eps_d=1e-4)
    model = train_gnf(
        model, Y_train, adj,
        n_epochs=n_epochs, lr=1e-3, batch_size=64,
        bptt=24, grad_clip=5.0, device=device, seed=seed,
    )
    model.eval()

    # Calibration
    mus_cal, ds_cal, Ls_cal, h_end = run_gnf_inference(model, Y_cal, adj, device=device)
    cal_scores = compute_mahalanobis_scores(Y_cal, mus_cal, ds_cal, Ls_cal, warmup=warmup)

    # Test with ACI
    mus_test, ds_test, Ls_test, _ = run_gnf_inference(model, Y_test, adj, h_init=h_end, device=device)
    T_test, N = Y_test.shape

    aci = ACIWrapper(alpha=alpha, gamma=gamma)
    coverages, widths, log_vols = [], [], []

    for t in range(T_test):
        qhat_t = aci.get_threshold(cal_scores)
        from src.metrics import woodbury_mahalanobis, compute_trace_cov, log_det_diag_plus_lr, log_unit_ball_volume
        r_t = Y_test[t] - mus_test[t]
        score_t = woodbury_mahalanobis(r_t, ds_test[t], Ls_test[t])
        inside = float(score_t <= qhat_t)
        coverages.append(inside)

        # Width and log-volume at step t
        trace_t = compute_trace_cov(ds_test[t], Ls_test[t])
        w_t = np.sqrt(max(qhat_t, 0.0)) * np.sqrt(trace_t) / np.sqrt(N)
        widths.append(w_t)

        if qhat_t > 0:
            log_det_t = log_det_diag_plus_lr(ds_test[t], Ls_test[t])
            lv_t = (log_unit_ball_volume(N) / N) + 0.5 * np.log(qhat_t) + (log_det_t / (2 * N))
            log_vols.append(lv_t)

        aci.update(missed=(inside == 0.0))

    return {
        "coverage": float(np.mean(coverages)),
        "width": float(np.mean(widths)),
        "log_volume": float(np.mean(log_vols)) if log_vols else float("nan"),
    }


def run_diag_gru_seed(
    dataset: dict,
    seed: int,
    alpha: float = ALPHA,
    warmup: int = WARMUP,
    n_epochs: int = 60,
    device: str = DEVICE,
) -> dict:
    """Train DiagGRU (no graph, diagonal covariance)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    Y_train = dataset["data_splits"]["train"].astype(np.float32)
    Y_cal = dataset["data_splits"]["cal"].astype(np.float32)
    Y_test = dataset["data_splits"]["test"].astype(np.float32)
    N = Y_train.shape[1]

    model = DiagGRU(N=N, h=32, eps_d=1e-4)
    model = train_diag_gru(
        model, Y_train, n_epochs=n_epochs, lr=1e-3,
        batch_size=64, bptt=24, grad_clip=5.0, device=device, seed=seed,
    )
    model.eval()
    model = model.to(device)

    def _infer(Y_np, h_init=None):
        Y_t = torch.tensor(Y_np, dtype=torch.float32, device=device)
        h0 = model.init_hidden(1).to(device) if h_init is None else torch.tensor(h_init, dtype=torch.float32, device=device)
        with torch.no_grad():
            mus, ds, h_f = model.run_sequence(Y_t, h_init=h0, teacher_forcing=True)
        return mus.cpu().numpy(), ds.cpu().numpy(), h_f.cpu().numpy()

    mus_cal, ds_cal, h_end = _infer(Y_cal)
    Ls_cal = np.zeros((len(Y_cal), N, 0))
    scores = compute_mahalanobis_scores(Y_cal, mus_cal, ds_cal, Ls_cal, warmup=warmup)
    qhat = conformal_quantile(scores, alpha)

    mus_test, ds_test, _ = _infer(Y_test, h_end)
    Ls_test = np.zeros((len(Y_test), N, 0))
    metrics = compute_metrics(Y_test, mus_test, ds_test, Ls_test, qhat)
    return metrics


def run_gcn_rank0_seed(
    dataset: dict,
    seed: int,
    alpha: float = ALPHA,
    warmup: int = WARMUP,
    n_epochs: int = 60,
    device: str = DEVICE,
) -> dict:
    """Train GCN-RANK-0 (GCN encoder + diagonal covariance)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    Y_train = dataset["data_splits"]["train"].astype(np.float32)
    Y_cal = dataset["data_splits"]["cal"].astype(np.float32)
    Y_test = dataset["data_splits"]["test"].astype(np.float32)
    adj = dataset["adj"].astype(np.float32)
    N = Y_train.shape[1]

    model = GCNRank0(N=N, h=32, eps_d=1e-4)
    model = train_gcn_rank0(
        model, Y_train, adj, n_epochs=n_epochs, lr=1e-3,
        batch_size=64, bptt=24, grad_clip=5.0, device=device, seed=seed,
    )
    model.eval()
    model = model.to(device)

    def _infer(Y_np, h_init=None):
        Y_t = torch.tensor(Y_np, dtype=torch.float32, device=device)
        A_t = torch.tensor(adj, dtype=torch.float32, device=device)
        h0 = model.init_hidden(1).to(device) if h_init is None else torch.tensor(h_init, dtype=torch.float32, device=device)
        with torch.no_grad():
            mus, ds, h_f = model.run_sequence(Y_t, A_t, h_init=h0, teacher_forcing=True)
        return mus.cpu().numpy(), ds.cpu().numpy(), h_f.cpu().numpy()

    mus_cal, ds_cal, h_end = _infer(Y_cal)
    Ls_cal = np.zeros((len(Y_cal), N, 0))
    scores = compute_mahalanobis_scores(Y_cal, mus_cal, ds_cal, Ls_cal, warmup=warmup)
    qhat = conformal_quantile(scores, alpha)

    mus_test, ds_test, _ = _infer(Y_test, h_end)
    Ls_test = np.zeros((len(Y_test), N, 0))
    metrics = compute_metrics(Y_test, mus_test, ds_test, Ls_test, qhat)
    return metrics


def run_kalman_fcp_seed(
    dataset: dict,
    seed: int,
    alpha: float = ALPHA,
    warmup: int = WARMUP,
    rho_scale: float = 0.8,
    sigma_Q: float = 1.0,
    sigma_R: float = 1.0,
) -> dict:
    """Run Kalman-FCP (Graph-LGSSM + conformal Mahalanobis)."""
    np.random.seed(seed)

    Y_cal = dataset["data_splits"]["cal"].astype(np.float64)
    Y_test = dataset["data_splits"]["test"].astype(np.float64)
    adj = dataset["adj"].astype(np.float64)
    N = Y_cal.shape[1]

    kalman = KalmanFCP(N=N, A_tilde=adj, rho_scale=rho_scale, sigma_Q=sigma_Q, sigma_R=sigma_R)
    kalman.compute_steady_state()

    mus_cal, Sigmas_cal, _ = kalman.run_inference(Y_cal)
    scores = compute_mahalanobis_scores_full_cov(Y_cal, mus_cal, Sigmas_cal, warmup=warmup)
    qhat = conformal_quantile(scores, alpha)

    mus_test, Sigmas_test, _ = kalman.run_inference(Y_test)
    # coverage using full covariance
    from src.conformal import compute_mahalanobis_scores_full_cov as _mah_full
    T_test = len(Y_test)
    N_dim = Y_test.shape[1]
    cov_inds = np.empty(T_test)
    for t in range(T_test):
        res = Y_test[t] - mus_test[t]
        try:
            v = np.linalg.solve(Sigmas_test[t], res)
        except Exception:
            v = np.linalg.lstsq(Sigmas_test[t], res, rcond=None)[0]
        score_t = max(0.0, float(np.dot(res, v)))
        cov_inds[t] = 1.0 if score_t <= qhat else 0.0

    # Width: sqrt(qhat) * sqrt(trace(Sigma)) / sqrt(N)
    traces = np.array([np.trace(Sigmas_test[t]) for t in range(T_test)])
    widths = np.sqrt(max(qhat, 0)) * np.sqrt(traces) / np.sqrt(N_dim)

    # Log-volume
    from src.metrics import log_unit_ball_volume
    log_kappa = log_unit_ball_volume(N_dim)
    sign, logdet = np.linalg.slogdet(Sigmas_test[0])
    if sign > 0:
        log_vol = (log_kappa / N_dim) + 0.5 * np.log(max(qhat, 1e-12)) + (logdet / (2 * N_dim))
    else:
        log_vol = float("nan")

    return {
        "coverage": float(cov_inds.mean()),
        "width": float(widths.mean()),
        "log_volume": float(log_vol),
    }


def run_static_cgif_seed(
    dataset: dict,
    seed: int,
    alpha: float = ALPHA,
    warmup: int = WARMUP,
) -> dict:
    """Run STATIC-CGIF (static training-block covariance)."""
    np.random.seed(seed)

    Y_train = dataset["data_splits"]["train"].astype(np.float64)
    Y_cal = dataset["data_splits"]["cal"].astype(np.float64)
    Y_test = dataset["data_splits"]["test"].astype(np.float64)
    N = Y_train.shape[1]

    static = StaticCGIF()
    static.fit(Y_train)

    mus_cal, Sigmas_cal = static.predict(Y_cal)
    scores = compute_mahalanobis_scores_full_cov(Y_cal, mus_cal, Sigmas_cal, warmup=warmup)
    qhat = conformal_quantile(scores, alpha)

    mus_test, Sigmas_test = static.predict(Y_test)
    T_test = len(Y_test)
    cov_inds = np.empty(T_test)
    for t in range(T_test):
        res = Y_test[t] - mus_test[t]
        try:
            v = np.linalg.solve(Sigmas_test[t], res)
        except Exception:
            v = np.linalg.lstsq(Sigmas_test[t], res, rcond=None)[0]
        score_t = max(0.0, float(np.dot(res, v)))
        cov_inds[t] = 1.0 if score_t <= qhat else 0.0

    traces = np.array([np.trace(Sigmas_test[t]) for t in range(T_test)])
    widths = np.sqrt(max(qhat, 0)) * np.sqrt(traces) / np.sqrt(N)

    from src.metrics import log_unit_ball_volume
    log_kappa = log_unit_ball_volume(N)
    sign, logdet = np.linalg.slogdet(Sigmas_test[0])
    if sign > 0:
        log_vol = (log_kappa / N) + 0.5 * np.log(max(qhat, 1e-12)) + (logdet / (2 * N))
    else:
        log_vol = float("nan")

    return {
        "coverage": float(cov_inds.mean()),
        "width": float(widths.mean()),
        "log_volume": float(log_vol),
    }


# ---------------------------------------------------------------------------
# Multi-seed aggregation
# ---------------------------------------------------------------------------

METHOD_RUNNERS = {
    "GNF": run_gnf_seed,
    "GNF+ACI": run_gnf_aci_seed,
    "DIAG-GRU": run_diag_gru_seed,
    "GCN-RANK-0": run_gcn_rank0_seed,
    "KALMAN-FCP": run_kalman_fcp_seed,
    "STATIC-CGIF": run_static_cgif_seed,
}


def run_all_methods(
    dataset: dict,
    n_seeds: int = 3,
    methods: list[str] | None = None,
    dataset_name: str = "dataset",
    n_epochs: int = 60,
    device: str = DEVICE,
) -> pd.DataFrame:
    """Run all methods for multiple seeds and return tidy results DataFrame."""
    if methods is None:
        methods = list(METHOD_RUNNERS.keys())

    rows = []
    for method in methods:
        runner = METHOD_RUNNERS[method]
        print(f"  Running {method} ...")
        for seed in range(n_seeds):
            try:
                if method in ("GNF", "GNF+ACI"):
                    metrics = runner(dataset, seed=seed, n_epochs=n_epochs, device=device)
                elif method in ("DIAG-GRU", "GCN-RANK-0"):
                    metrics = runner(dataset, seed=seed, n_epochs=n_epochs, device=device)
                else:
                    metrics = runner(dataset, seed=seed)
                row = {
                    "dataset": dataset_name,
                    "method": method,
                    "seed": seed,
                    **metrics,
                }
                rows.append(row)
                print(f"    seed={seed}: cov={metrics['coverage']:.3f}  width={metrics['width']:.3f}")
            except Exception as e:
                print(f"    seed={seed} FAILED: {e}")

    return pd.DataFrame(rows)


def aggregate_df(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate over seeds: mean and std for each dataset-method pair."""
    grp = df.groupby(["dataset", "method"])
    agg = grp[["coverage", "width", "log_volume"]].agg(["mean", "std"]).round(4)
    agg.columns = ["_".join(c) for c in agg.columns]
    return agg.reset_index()
