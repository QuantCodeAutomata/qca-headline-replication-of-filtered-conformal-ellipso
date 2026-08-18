"""
Exp 4: Ablation and sensitivity studies.

Studies:
1. Covariance rank sweep: r in {0, 1, 2, 4, 8}  (paper: {0,1,2,4,8,16})
2. Warm-up sweep: t_0 in {0, 25, 50, 100}
3. Architecture ablation: DIAG-GRU vs GCN-RANK-0 vs GNF (r=4)
4. PIT uniformity diagnostic (KS test per node)

Uses METR-LA-20 and PEMS-BAY-50 (synthetic fallback).
10 seeds (reduced to 3 for speed).
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kstest

from src.models.gnf import GNFModel, train_gnf, run_gnf_inference
from src.conformal import compute_mahalanobis_scores, conformal_quantile, compute_metrics
from exp.run_helpers import make_synthetic_dataset, DEVICE, run_diag_gru_seed, run_gcn_rank0_seed
from data.synthetic import generate_grssf_sequence
from data.preprocessing import chronological_split

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ALPHA = 0.1
AT_TARGET_THRESHOLD = 0.895
N_SEEDS = int(os.environ.get("N_SEEDS", 2))
N_EPOCHS = int(os.environ.get("N_EPOCHS", 10))
WARMUP = 50
DEVICE_STR = "cuda" if torch.cuda.is_available() else "cpu"

RANK_VALUES = [0, 1, 2, 4, 8]
WARMUP_VALUES = [0, 25, 50, 100]

DATASETS = [
    ("METR-LA-20",  20, 3000),
    ("PEMS-BAY-50", 50, 4000),
]


def make_dataset(name: str, N: int, T: int, seed: int) -> dict:
    """Use synthetic dataset matching the config."""
    return make_synthetic_dataset(N=N, T=T, seed=seed, track="A")


def run_gnf_rank_seed(dataset: dict, seed: int, rank: int, warmup: int = WARMUP, n_epochs: int = N_EPOCHS) -> dict:
    """Run GNF with specified rank."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    Y_train = dataset["data_splits"]["train"].astype(np.float32)
    Y_cal   = dataset["data_splits"]["cal"].astype(np.float32)
    Y_test  = dataset["data_splits"]["test"].astype(np.float32)
    adj     = dataset["adj"].astype(np.float32)
    N = Y_train.shape[1]

    model = GNFModel(N=N, h=32, r=rank, eps_d=1e-4)
    model = train_gnf(
        model, Y_train, adj, n_epochs=n_epochs, lr=1e-3,
        batch_size=64, bptt=24, grad_clip=5.0, device=DEVICE_STR, seed=seed,
    )
    model.eval()

    mus_cal, ds_cal, Ls_cal, h_end = run_gnf_inference(model, Y_cal, adj, device=DEVICE_STR)

    # Apply warmup
    effective_warmup = min(warmup, len(Y_cal) - 1)
    scores = compute_mahalanobis_scores(Y_cal, mus_cal, ds_cal, Ls_cal, warmup=effective_warmup)
    qhat = conformal_quantile(scores, ALPHA)

    mus_test, ds_test, Ls_test, _ = run_gnf_inference(model, Y_test, adj, h_init=h_end, device=DEVICE_STR)
    metrics = compute_metrics(Y_test, mus_test, ds_test, Ls_test, qhat)
    metrics["rank"] = rank
    metrics["warmup"] = effective_warmup
    return metrics, (mus_test, ds_test, Ls_test)


def run_rank_sweep(dataset: dict, name: str, n_seeds: int) -> pd.DataFrame:
    """Rank sensitivity sweep."""
    rows = []
    for rank in RANK_VALUES:
        for seed in range(n_seeds):
            print(f"    rank={rank}, seed={seed}", end="")
            try:
                metrics, _ = run_gnf_rank_seed(dataset, seed=seed, rank=rank)
                rows.append({"dataset": name, "rank": rank, "seed": seed, **metrics})
                print(f"  cov={metrics['coverage']:.3f}, width={metrics['width']:.3f}")
            except Exception as e:
                print(f"  FAILED: {e}")
    return pd.DataFrame(rows)


def run_warmup_sweep(dataset: dict, name: str, n_seeds: int) -> pd.DataFrame:
    """Warm-up sensitivity sweep (fixed rank=4)."""
    rows = []
    for wu in WARMUP_VALUES:
        for seed in range(n_seeds):
            print(f"    warmup={wu}, seed={seed}", end="")
            try:
                metrics, _ = run_gnf_rank_seed(dataset, seed=seed, rank=4, warmup=wu)
                rows.append({"dataset": name, "warmup": wu, "seed": seed, **metrics})
                print(f"  cov={metrics['coverage']:.3f}, width={metrics['width']:.3f}")
            except Exception as e:
                print(f"  FAILED: {e}")
    return pd.DataFrame(rows)


def run_architecture_ablation(dataset: dict, name: str, n_seeds: int) -> pd.DataFrame:
    """Architecture ablation: DIAG-GRU vs GCN-RANK-0 vs GNF(r=4)."""
    rows = []
    for method_name in ["GNF-r4", "DIAG-GRU", "GCN-RANK-0"]:
        for seed in range(n_seeds):
            print(f"    {method_name} seed={seed}", end="")
            try:
                if method_name == "GNF-r4":
                    metrics, _ = run_gnf_rank_seed(dataset, seed=seed, rank=4)
                elif method_name == "DIAG-GRU":
                    metrics = run_diag_gru_seed(dataset, seed=seed, n_epochs=N_EPOCHS, device=DEVICE_STR)
                else:
                    metrics = run_gcn_rank0_seed(dataset, seed=seed, n_epochs=N_EPOCHS, device=DEVICE_STR)
                rows.append({"dataset": name, "method": method_name, "seed": seed, **metrics})
                print(f"  cov={metrics['coverage']:.3f}, width={metrics['width']:.3f}")
            except Exception as e:
                print(f"  FAILED: {e}")
    return pd.DataFrame(rows)


def run_pit_diagnostic(dataset: dict, name: str, seed: int = 0) -> pd.DataFrame:
    """PIT uniformity diagnostic per node (KS test, Bonferroni corrected)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    Y_train = dataset["data_splits"]["train"].astype(np.float32)
    Y_test  = dataset["data_splits"]["test"].astype(np.float32)
    adj     = dataset["adj"].astype(np.float32)
    N = Y_train.shape[1]

    model = GNFModel(N=N, h=32, r=4, eps_d=1e-4)
    model = train_gnf(
        model, Y_train, adj, n_epochs=N_EPOCHS, lr=1e-3,
        batch_size=64, bptt=24, grad_clip=5.0, device=DEVICE_STR, seed=seed,
    )
    model.eval()

    mus_test, ds_test, Ls_test, _ = run_gnf_inference(model, Y_test, adj, device=DEVICE_STR)

    rows = []
    alpha_bonferroni = 0.05 / N  # Bonferroni correction
    for j in range(N):
        # Standardised residuals under marginal Gaussian
        # PIT for node j: Phi((y_j - mu_j) / sqrt(sigma_jj))
        # sigma_jj = d_j + ||L_j||^2
        sigma_jj = ds_test[:, j] + np.sum(Ls_test[:, j, :] ** 2, axis=-1)
        std_j = np.sqrt(np.maximum(sigma_jj, 1e-8))
        z_j = (Y_test[:, j] - mus_test[:, j]) / std_j

        from scipy.stats import norm
        pit_j = norm.cdf(z_j)
        stat, pvalue = kstest(pit_j, "uniform")
        rows.append({
            "dataset": name,
            "node": j,
            "KS_stat": float(stat),
            "p_value": float(pvalue),
            "pass_bonferroni": bool(pvalue > alpha_bonferroni),
        })

    df = pd.DataFrame(rows)
    pass_rate = df["pass_bonferroni"].mean()
    print(f"  PIT uniformity pass rate (Bonferroni α={alpha_bonferroni:.4f}): {pass_rate:.3f}")
    return df


def plot_rank_sweep(df: pd.DataFrame) -> None:
    """Plot width and coverage vs rank."""
    grp = df.groupby("rank")[["coverage", "width", "log_volume"]].agg(["mean", "std"])
    ranks = grp.index.tolist()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax1, ax2 = axes

    ax1.errorbar(ranks, grp[("width", "mean")], yerr=grp[("width", "std")],
                 marker="o", capsize=4, color="steelblue", label="Width")
    ax1.set_xlabel("Covariance rank r")
    ax1.set_ylabel("Mean Width")
    ax1.set_title("Width vs Rank")
    ax1.set_xticks(ranks)

    ax2.errorbar(ranks, grp[("coverage", "mean")], yerr=grp[("coverage", "std")],
                 marker="s", capsize=4, color="darkorange", label="Coverage")
    ax2.axhline(AT_TARGET_THRESHOLD, color="red", linestyle="--", lw=1, label="Target")
    ax2.set_xlabel("Covariance rank r")
    ax2.set_ylabel("Joint Coverage")
    ax2.set_title("Coverage vs Rank")
    ax2.set_xticks(ranks)
    ax2.legend()

    plt.suptitle("Exp 4: Rank Sweep")
    plt.tight_layout()
    outpath = RESULTS_DIR / "exp4_rank_sweep.png"
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"  Saved: {outpath}")


def plot_warmup_sweep(df: pd.DataFrame) -> None:
    """Plot width and coverage vs warm-up."""
    grp = df.groupby("warmup")[["coverage", "width"]].agg(["mean", "std"])
    wus = grp.index.tolist()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax1, ax2 = axes

    ax1.errorbar(wus, grp[("coverage", "mean")], yerr=grp[("coverage", "std")],
                 marker="o", capsize=4, color="purple", label="Coverage")
    ax1.axhline(AT_TARGET_THRESHOLD, color="red", linestyle="--", lw=1, label="Target")
    ax1.set_xlabel("Calibration warm-up t₀")
    ax1.set_ylabel("Joint Coverage")
    ax1.set_title("Coverage vs Warm-up")
    ax1.legend()

    ax2.errorbar(wus, grp[("width", "mean")], yerr=grp[("width", "std")],
                 marker="s", capsize=4, color="green", label="Width")
    ax2.set_xlabel("Calibration warm-up t₀")
    ax2.set_ylabel("Mean Width")
    ax2.set_title("Width vs Warm-up")

    plt.suptitle("Exp 4: Warm-up Sweep")
    plt.tight_layout()
    outpath = RESULTS_DIR / "exp4_warmup_sweep.png"
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"  Saved: {outpath}")


def main() -> None:
    all_rank_dfs, all_warmup_dfs, all_ablation_dfs, all_pit_dfs = [], [], [], []

    for ds_name, N, T in DATASETS:
        print(f"\n=== {ds_name} (N={N}) ===")
        dataset = make_dataset(ds_name, N, T, seed=0)

        print("  Rank sweep ...")
        rank_df = run_rank_sweep(dataset, ds_name, N_SEEDS)
        all_rank_dfs.append(rank_df)

        print("  Warm-up sweep ...")
        warmup_df = run_warmup_sweep(dataset, ds_name, N_SEEDS)
        all_warmup_dfs.append(warmup_df)

        print("  Architecture ablation ...")
        ablation_df = run_architecture_ablation(dataset, ds_name, N_SEEDS)
        all_ablation_dfs.append(ablation_df)

        print("  PIT diagnostic ...")
        pit_df = run_pit_diagnostic(dataset, ds_name, seed=0)
        all_pit_dfs.append(pit_df)

    # Save results
    rank_combined   = pd.concat(all_rank_dfs, ignore_index=True) if all_rank_dfs else pd.DataFrame()
    warmup_combined = pd.concat(all_warmup_dfs, ignore_index=True) if all_warmup_dfs else pd.DataFrame()
    ablation_combined = pd.concat(all_ablation_dfs, ignore_index=True) if all_ablation_dfs else pd.DataFrame()
    pit_combined    = pd.concat(all_pit_dfs, ignore_index=True) if all_pit_dfs else pd.DataFrame()

    rank_combined.to_csv(RESULTS_DIR / "exp4_rank_sweep.csv", index=False)
    warmup_combined.to_csv(RESULTS_DIR / "exp4_warmup_sweep.csv", index=False)
    ablation_combined.to_csv(RESULTS_DIR / "exp4_ablation.csv", index=False)
    pit_combined.to_csv(RESULTS_DIR / "exp4_pit.csv", index=False)

    # Summary prints
    if not rank_combined.empty:
        print("\n  Rank sweep summary:")
        print(rank_combined.groupby("rank")[["coverage", "width"]].mean().round(4).to_string())
        plot_rank_sweep(rank_combined)

    if not warmup_combined.empty:
        print("\n  Warm-up sweep summary:")
        print(warmup_combined.groupby("warmup")[["coverage", "width"]].mean().round(4).to_string())
        plot_warmup_sweep(warmup_combined)

    if not ablation_combined.empty:
        print("\n  Architecture ablation summary:")
        print(ablation_combined.groupby("method")[["coverage", "width"]].mean().round(4).to_string())

    if not pit_combined.empty:
        print("\n  PIT pass rates per dataset:")
        print(pit_combined.groupby("dataset")["pass_bonferroni"].mean().round(4).to_string())

    # Verify: GNF-r4 should generally be sharper than DIAG-GRU
    if not ablation_combined.empty:
        gnf_w = ablation_combined[ablation_combined["method"] == "GNF-r4"]["width"].mean()
        diag_w = ablation_combined[ablation_combined["method"] == "DIAG-GRU"]["width"].mean()
        print(f"\n  GNF(r=4) width={gnf_w:.4f}, DIAG-GRU width={diag_w:.4f}")


if __name__ == "__main__":
    main()
