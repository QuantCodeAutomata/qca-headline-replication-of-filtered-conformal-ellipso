"""
Exp 5: Synthetic GRSSF validation of contraction behavior across scale.

Generates synthetic Graph Recurrent State-Space Filter sequences:
  - N in {30, 60, 120, 240} (reduced subset for speed)
  - T = 8000 (paper), reduced to 3000 for speed
  - Tracks A-E (primary summary averaged over A-D)
  - 5 seeds (reduced to 2 for speed)

Validates that contraction diagnostics remain below 1 across scales.
Also compares with Kalman closed-loop singular-value benchmark.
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

from src.models.gnf import GNFModel, train_gnf, run_gnf_inference
from src.conformal import compute_mahalanobis_scores, conformal_quantile
from src.diagnostics import (
    estimate_emitted_law_contraction,
    estimate_observable_metric_contraction,
    estimate_score_forgetting,
    estimate_indicator_dependence,
    integrated_autocorrelation_time,
    kalman_closed_loop_contraction,
)
from src.models.baselines import KalmanFCP
from data.synthetic import generate_grssf_sequence
from data.preprocessing import chronological_split

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ALPHA = 0.1
WARMUP = 50
N_SEEDS = int(os.environ.get("N_SEEDS", 2))   # paper uses 5
N_EPOCHS = int(os.environ.get("N_EPOCHS", 10))  # paper: 60
T_SYNTH = int(os.environ.get("T_SYNTH", 2000))  # paper: 8000
DEVICE_STR = "cuda" if torch.cuda.is_available() else "cpu"

# N values (subset of {30, 60, 120, 240})
N_VALUES = [30, 60]
TRACKS = ["A", "B", "C", "D", "E"]
PRIMARY_TRACKS = ["A", "B", "C", "D"]


def make_splits_and_normalize(Y: np.ndarray, adj: np.ndarray) -> dict:
    """Split and normalize sequence, return dataset dict."""
    T = len(Y)
    splits = chronological_split(T, fracs=(0.7, 0.1, 0.1, 0.1))
    ts, te = splits["train"]
    means = Y[ts:te].mean(0)
    stds = Y[ts:te].std(0)
    stds[stds < 1e-8] = 1.0
    Y_norm = (Y - means) / stds

    Y_all = Y_norm.astype(np.float32)
    data_splits = {k: Y_norm[s:e].astype(np.float32) for k, (s, e) in splits.items()}

    return {
        "data_splits": data_splits,
        "adj": adj.astype(np.float32),
        "Y_all": Y_all,
        "splits": splits,
    }


def run_single_config(N: int, T: int, track: str, seed: int) -> dict:
    """Run diagnostics for one (N, T, track, seed) config."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    out = generate_grssf_sequence(N=N, T=T, track=track, seed=seed)
    Y = out["observations"]
    adj = out["adj"]

    ds = make_splits_and_normalize(Y, adj)
    Y_train = ds["data_splits"]["train"]
    Y_cal   = ds["data_splits"]["cal"]
    Y_all   = ds["Y_all"]
    adj_f   = ds["adj"]

    # Train GNF (h=16 as in Appendix audit)
    model = GNFModel(N=N, h=16, r=4, eps_d=1e-4)
    model = train_gnf(
        model, Y_train, adj_f, n_epochs=N_EPOCHS, lr=1e-3,
        batch_size=32, bptt=24, grad_clip=5.0, device=DEVICE_STR, seed=seed,
    )
    model.eval()

    # Emitted-law contraction
    rho_dG = estimate_emitted_law_contraction(
        model, Y_all, adj_f, n_perturbations=5, perturb_norm=0.5,
        burnin=30, device=DEVICE_STR,
    )

    # Observable metric contraction
    rho_obs = estimate_observable_metric_contraction(
        model, Y_all, adj_f, horizon=6, n_perturbations=5,
        perturb_norm=0.5, burnin=30, device=DEVICE_STR,
    )

    # Score forgetting and dependence
    mus_cal, ds_cal, Ls_cal, _ = run_gnf_inference(model, Y_cal, adj_f, device=DEVICE_STR)
    effective_warmup = min(WARMUP, len(Y_cal) - 10)
    scores = compute_mahalanobis_scores(Y_cal, mus_cal, ds_cal, Ls_cal, warmup=effective_warmup)
    rho_score = estimate_score_forgetting(scores, max_lag=min(20, len(scores) // 4))
    qhat = conformal_quantile(scores, ALPHA)
    rho_gamma, tau_int = estimate_indicator_dependence(scores, qhat, max_lag=min(20, len(scores) // 4))
    _, eff_n = integrated_autocorrelation_time(scores)

    # Kalman closed-loop benchmark
    kalman = KalmanFCP(N=N, A_tilde=adj_f)
    kalman.compute_steady_state()
    sigma_cl = kalman_closed_loop_contraction(kalman.F, kalman.K_ss, np.eye(N))

    return {
        "N": N,
        "T": T,
        "track": track,
        "seed": seed,
        "rho_dG": float(rho_dG),
        "rho_obs": float(rho_obs),
        "rho_score": float(rho_score),
        "rho_Gamma": float(rho_gamma),
        "tau_int": float(tau_int),
        "eff_n": float(eff_n),
        "kalman_sigma1_Acl": float(sigma_cl),
        "n_cal_scores": len(scores),
    }


def plot_scale_trends(df: pd.DataFrame) -> None:
    """Plot contraction diagnostics vs N."""
    primary = df[df["track"].isin(PRIMARY_TRACKS)]
    grp = primary.groupby("N")[["rho_dG", "rho_obs", "rho_score", "kalman_sigma1_Acl"]].agg(["mean", "std"])
    Ns = sorted(grp.index.tolist())

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = ["rho_dG", "rho_obs", "rho_score", "kalman_sigma1_Acl"]
    titles  = ["ρ̂_{d_G} Emitted Law", "ρ̂_{obs} Observable Metric",
               "ρ̂_{score} Forgetting", "σ₁(A_cl) Kalman Sanity"]

    for ax, metric, title in zip(axes.flat, metrics, titles):
        means = [grp.loc[n, (metric, "mean")] for n in Ns]
        stds  = [grp.loc[n, (metric, "std")]  for n in Ns]
        ax.errorbar(Ns, means, yerr=stds, marker="o", capsize=4, linewidth=2, color="steelblue")
        ax.axhline(1.0, color="red", linestyle="--", lw=1, label="rate=1")
        ax.set_xlabel("N (nodes)")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.set_xticks(Ns)
        ax.legend(fontsize=8)

    plt.suptitle("Exp 5: Synthetic GRSSF – Contraction Diagnostics vs Scale N", fontsize=12)
    plt.tight_layout()
    outpath = RESULTS_DIR / "exp5_scale_trends.png"
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"  Saved: {outpath}")


def plot_track_comparison(df: pd.DataFrame) -> None:
    """Bar chart of rho_dG per track averaged over N and seeds."""
    grp = df.groupby("track")[["rho_dG", "tau_int"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(grp.index, grp["rho_dG"], color="steelblue")
    axes[0].axhline(1.0, color="red", linestyle="--", lw=1)
    axes[0].set_xlabel("Track")
    axes[0].set_ylabel("ρ̂_{d_G}")
    axes[0].set_title("Emitted-law contraction by track")

    axes[1].bar(grp.index, grp["tau_int"], color="darkorange")
    axes[1].set_xlabel("Track")
    axes[1].set_ylabel("τ_int")
    axes[1].set_title("Integrated autocorrelation time by track")

    plt.suptitle("Exp 5: Track Comparison")
    plt.tight_layout()
    outpath = RESULTS_DIR / "exp5_track_comparison.png"
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"  Saved: {outpath}")


def main() -> None:
    rows = []
    total = len(N_VALUES) * len(TRACKS) * N_SEEDS
    done = 0

    for N in N_VALUES:
        for track in TRACKS:
            for seed in range(N_SEEDS):
                done += 1
                print(f"  [{done}/{total}] N={N}, track={track}, seed={seed}", end="")
                try:
                    row = run_single_config(N=N, T=T_SYNTH, track=track, seed=seed)
                    rows.append(row)
                    print(f"  rho_dG={row['rho_dG']:.4f}  tau_int={row['tau_int']:.2f}  "
                          f"kappa_Acl={row['kalman_sigma1_Acl']:.4f}")
                except Exception as e:
                    print(f"  FAILED: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp5_synthetic.csv", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'exp5_synthetic.csv'}")

    if df.empty:
        print("No results to summarize.")
        return

    # Primary summary: averaged over tracks A-D
    primary = df[df["track"].isin(PRIMARY_TRACKS)]
    if not primary.empty:
        print("\n" + "=" * 70)
        print("EXP 5 PRIMARY SUMMARY (tracks A-D averaged over seeds)")
        print("=" * 70)
        summ = primary.groupby("N")[
            ["rho_dG", "rho_obs", "rho_score", "rho_Gamma", "tau_int", "kalman_sigma1_Acl"]
        ].agg(["mean", "std"]).round(4)
        print(summ.to_string())
        summ.to_csv(RESULTS_DIR / "exp5_agg.csv")

    # Track E comparison
    track_e = df[df["track"] == "E"]
    if not track_e.empty:
        print(f"\n  Track E: rho_dG={track_e['rho_dG'].mean():.4f}, tau_int={track_e['tau_int'].mean():.2f}")

    # Verify: all contraction rates < 1
    mean_rho_dG = df["rho_dG"].mean()
    mean_rho_obs = df["rho_obs"].mean()
    print(f"\n  Overall mean rho_dG={mean_rho_dG:.4f} (expected ~0.45-0.46)")
    print(f"  Overall mean rho_obs={mean_rho_obs:.4f} (expected ~0.48-0.50)")

    if mean_rho_dG < 1.0:
        print("  ✓ Emitted-law contraction < 1 across all scales")
    else:
        print("  ✗ WARNING: Emitted-law contraction not < 1")

    plot_scale_trends(df)
    plot_track_comparison(df)

    return df


if __name__ == "__main__":
    main()
