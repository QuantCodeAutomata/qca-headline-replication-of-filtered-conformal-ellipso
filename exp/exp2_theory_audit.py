"""
Exp 2: Theory-audit diagnostics for contraction, score forgetting, and dependence.

Estimates:
  - Emitted-law contraction  rhohat_{d_G}  (Bures-Wasserstein)
  - Observable metric contraction  rhohat_{D_{theta,L_o}}
  - Score forgetting  rhohat_score
  - Threshold-indicator dependence  rhohat_Gamma
  - Integrated autocorrelation time  tau_int

Uses GNF with hidden width h=16 (as in Appendix E.15).
Synthetic GRSSF sequences; optionally also real-data cells.
5 seeds for synthetic, N={30, 60, 120} (reduced from {30,60,120,240} for speed).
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
N_SEEDS = int(os.environ.get("N_SEEDS", 3))
N_EPOCHS = int(os.environ.get("N_EPOCHS", 10))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Reduced N set for speed; paper uses {30, 60, 120, 240}
N_VALUES = [30, 60]
TRACKS = ["A", "B", "C", "D"]  # primary tracks (E omitted from averages)
T_SYNTH = int(os.environ.get("T_SYNTH", 1500))  # paper uses 8000; reduced for speed


def make_dataset_splits(Y: np.ndarray) -> dict:
    """Split and normalize a synthetic sequence."""
    T = len(Y)
    splits = chronological_split(T)
    ts, te = splits["train"]
    means = Y[ts:te].mean(0)
    stds = Y[ts:te].std(0)
    stds[stds < 1e-8] = 1.0
    Y_norm = (Y - means) / stds
    return {k: Y_norm[s:e] for k, (s, e) in splits.items()}


def run_audit_single(N: int, T: int, track: str, seed: int) -> dict:
    """Run theory audit for one (N, track, seed) configuration."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    out = generate_grssf_sequence(N=N, T=T, track=track, seed=seed)
    Y_full = out["observations"]
    adj = out["adj"]

    splits = make_dataset_splits(Y_full)
    Y_train = splits["train"].astype(np.float32)
    Y_cal   = splits["cal"].astype(np.float32)
    Y_all   = np.concatenate([splits["train"], splits["val"],
                               splits["cal"], splits["test"]], axis=0).astype(np.float32)

    # Train GNF with h=16 (audit mode, per Appendix E.15)
    model = GNFModel(N=N, h=16, r=4, eps_d=1e-4)
    model = train_gnf(
        model, Y_train, adj, n_epochs=N_EPOCHS, lr=1e-3,
        batch_size=32, bptt=24, grad_clip=5.0, device=DEVICE, seed=seed,
    )
    model.eval()

    # 1. Emitted-law contraction (stride=5 inside _run_two_trajectories for speed)
    rho_dG = estimate_emitted_law_contraction(
        model, Y_all, adj, n_perturbations=3, perturb_norm=0.5,
        burnin=20, device=DEVICE,
    )

    # 2. Observable metric contraction
    rho_obs = estimate_observable_metric_contraction(
        model, Y_all, adj, horizon=8, n_perturbations=3,
        perturb_norm=0.5, burnin=20, device=DEVICE,
    )

    # 3. Score forgetting
    mus_cal, ds_cal, Ls_cal, _ = run_gnf_inference(model, Y_cal, adj, device=DEVICE)
    scores = compute_mahalanobis_scores(Y_cal, mus_cal, ds_cal, Ls_cal, warmup=WARMUP)
    rho_score = estimate_score_forgetting(scores, max_lag=min(30, len(scores) // 4))

    # 4. Threshold-indicator dependence
    qhat = conformal_quantile(scores, ALPHA)
    rho_gamma, tau_int = estimate_indicator_dependence(scores, qhat, max_lag=min(30, len(scores) // 4))

    # 5. IAT
    _, eff_n = integrated_autocorrelation_time(scores)

    # 6. Kalman closed-loop contraction (sanity check)
    kalman = KalmanFCP(N=N, A_tilde=adj)
    kalman.compute_steady_state()
    K = kalman.K_ss
    F = kalman.F
    C = np.eye(N)
    sigma_cl = kalman_closed_loop_contraction(F, K, C)

    return {
        "N": N,
        "track": track,
        "seed": seed,
        "rho_dG": float(rho_dG),
        "rho_obs": float(rho_obs),
        "rho_score": float(rho_score),
        "rho_Gamma": float(rho_gamma),
        "tau_int": float(tau_int),
        "eff_n": float(eff_n),
        "kalman_sigma1_Acl": float(sigma_cl),
    }


def plot_contraction_by_N(df: pd.DataFrame) -> None:
    """Plot contraction rate vs N."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    metrics = ["rho_dG", "rho_obs", "rho_score"]
    labels  = ["ρ̂_{d_G} (emitted law)", "ρ̂_{obs} (observable metric)", "ρ̂_{score} (score forgetting)"]

    grp = df.groupby("N")[metrics].agg(["mean", "std"])
    Ns = grp.index.tolist()

    for ax, metric, label in zip(axes, metrics, labels):
        means = grp[(metric, "mean")]
        stds  = grp[(metric, "std")]
        ax.errorbar(Ns, means, yerr=stds, marker="o", capsize=4, linewidth=2)
        ax.axhline(1.0, color="red", linestyle="--", label="rate=1 (no contraction)")
        ax.set_xlabel("N (number of nodes)")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.set_xticks(Ns)

    plt.suptitle("Exp 2: Contraction Diagnostics vs Scale N", fontsize=12)
    plt.tight_layout()
    outpath = RESULTS_DIR / "exp2_contraction_vs_N.png"
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"  Saved: {outpath}")


def plot_tau_int(df: pd.DataFrame) -> None:
    """Plot integrated autocorrelation time."""
    grp = df.groupby("N")[["tau_int", "eff_n"]].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(grp.index.astype(str), grp["tau_int"], color="steelblue", label="τ_int")
    ax.set_xlabel("N")
    ax.set_ylabel("Integrated autocorrelation time τ_int")
    ax.set_title("Exp 2: IAT vs Scale")
    ax.legend()
    plt.tight_layout()
    outpath = RESULTS_DIR / "exp2_tau_int.png"
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"  Saved: {outpath}")


def main() -> None:
    rows = []
    for N in N_VALUES:
        for track in TRACKS:
            for seed in range(N_SEEDS):
                print(f"  Audit: N={N}, track={track}, seed={seed}")
                try:
                    row = run_audit_single(N=N, T=T_SYNTH, track=track, seed=seed)
                    rows.append(row)
                    print(f"    rho_dG={row['rho_dG']:.4f}  rho_obs={row['rho_obs']:.4f}  "
                          f"tau_int={row['tau_int']:.2f}")
                except Exception as e:
                    print(f"    FAILED: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp2_diagnostics.csv", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'exp2_diagnostics.csv'}")

    if df.empty:
        print("No results to summarize.")
        return

    # Average over tracks A-D and seeds
    agg = df[df["track"].isin(["A", "B", "C", "D"])].groupby("N")[
        ["rho_dG", "rho_obs", "rho_score", "rho_Gamma", "tau_int", "eff_n", "kalman_sigma1_Acl"]
    ].agg(["mean", "std"]).round(4)

    print("\n" + "=" * 70)
    print("EXP 2 SUMMARY (mean over tracks A-D and seeds)")
    print("=" * 70)
    print(agg.to_string())

    agg.to_csv(RESULTS_DIR / "exp2_agg.csv")

    plot_contraction_by_N(df[df["track"].isin(TRACKS)])
    plot_tau_int(df[df["track"].isin(TRACKS)])

    # Verify diagnostics are below 1
    mean_rho_dG = df["rho_dG"].mean()
    print(f"\n  Mean rho_dG={mean_rho_dG:.4f}  (expected ~0.45-0.46)")
    assert mean_rho_dG < 1.0, "Emitted-law contraction should be < 1"


if __name__ == "__main__":
    main()
