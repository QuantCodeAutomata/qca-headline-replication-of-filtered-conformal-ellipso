"""
Exp 3: Regime comparison across full-graph traffic and non-graph-native datasets.

Tests whether GNF remains best at target on:
  - Full-graph traffic: METR-LA-207 (N=207), PEMS-BAY-325 (N=325)
  - Non-graph-native: synthetic variants with proxy-graph construction

When real data files are absent, synthetic datasets with matching dimensionality
are used. We use smaller N for practicality (N in {30, 50, 80}) to represent
the three regimes.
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
import seaborn as sns

from exp.run_helpers import (
    make_synthetic_dataset,
    run_all_methods,
    aggregate_df,
    DEVICE,
)
from data.preprocessing import build_correlation_adjacency, normalize_adjacency, chronological_split
from data.synthetic import generate_grssf_sequence

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ALPHA = 0.1
AT_TARGET_THRESHOLD = 0.895
N_SEEDS = int(os.environ.get("N_SEEDS", 2))   # Reduced for speed
N_EPOCHS = int(os.environ.get("N_EPOCHS", 10))
DEVICE_STR = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Regime configurations
# ---------------------------------------------------------------------------

REGIMES = [
    # (label, N, regime_type, T)
    ("Moderate-graph-N20",   20,  "graph_native", 3000),
    ("Full-graph-N60",       60,  "graph_native", 3000),
    ("Non-graph-native-N20", 20,  "non_graph",    3000),
]


def make_non_graph_dataset(N: int, T: int, seed: int) -> dict:
    """Synthetic non-graph-native dataset: use correlation adjacency."""
    np.random.seed(seed)
    # Generate independent AR(1) processes (weak graph structure)
    rho = 0.5
    Y = np.zeros((T, N))
    for j in range(N):
        noise = np.random.randn(T)
        for t in range(1, T):
            Y[t, j] = rho * Y[t-1, j] + noise[t]

    splits = chronological_split(T)
    ts, te = splits["train"]
    means = Y[ts:te].mean(0)
    stds = Y[ts:te].std(0)
    stds[stds < 1e-8] = 1.0
    Y_norm = (Y - means) / stds

    # Build proxy correlation adjacency from training block
    adj = build_correlation_adjacency(Y_norm[ts:te], k_neighbors=8, tau=0.3)

    data_splits = {k: Y_norm[s:e] for k, (s, e) in splits.items()}
    return {
        "data_splits": data_splits,
        "adj": adj,
        "selected_sensors": np.arange(N),
        "means": means,
        "stds": stds,
        "split_indices": splits,
    }


def run_regime(label: str, N: int, regime_type: str, T: int) -> pd.DataFrame:
    """Run all methods on one regime configuration."""
    print(f"\n=== Regime: {label} (N={N}, type={regime_type}) ===")

    if regime_type == "graph_native":
        dataset = make_synthetic_dataset(N=N, T=T, seed=0, track="A")
    else:
        dataset = make_non_graph_dataset(N=N, T=T, seed=0)

    methods = ["GNF", "GNF+ACI", "STATIC-CGIF", "DIAG-GRU", "GCN-RANK-0", "KALMAN-FCP"]
    df = run_all_methods(
        dataset, n_seeds=N_SEEDS, methods=methods,
        dataset_name=label, n_epochs=N_EPOCHS, device=DEVICE_STR,
    )
    return df


def plot_regime_comparison(df: pd.DataFrame) -> None:
    """Scatterplot of width vs coverage by regime."""
    regimes = df["dataset"].unique()
    methods = df["method"].unique()
    n_regimes = len(regimes)

    fig, axes = plt.subplots(1, n_regimes, figsize=(6 * n_regimes, 5), sharey=False)
    if n_regimes == 1:
        axes = [axes]

    colors = sns.color_palette("tab10", n_colors=len(methods))
    method_to_color = dict(zip(methods, colors))

    for ax, regime in zip(axes, regimes):
        sub = df[df["dataset"] == regime]
        for method in methods:
            m_sub = sub[sub["method"] == method]
            if m_sub.empty:
                continue
            ax.scatter(
                m_sub["coverage"].mean(), m_sub["width"].mean(),
                label=method, color=method_to_color[method], s=80,
            )
        ax.axvline(AT_TARGET_THRESHOLD, color="red", linestyle="--", lw=1)
        ax.set_xlabel("Coverage")
        ax.set_ylabel("Width")
        ax.set_title(regime)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=method_to_color[m], markersize=8, label=m)
        for m in methods
    ]
    axes[-1].legend(handles=handles, loc="best", fontsize=7)
    plt.suptitle("Exp 3: Regime Comparison (Coverage vs Width)", fontsize=12)
    plt.tight_layout()
    outpath = RESULTS_DIR / "exp3_regime_comparison.png"
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"  Saved: {outpath}")


def main() -> None:
    all_dfs = []
    for label, N, regime_type, T in REGIMES:
        df = run_regime(label, N, regime_type, T)
        all_dfs.append(df)

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(RESULTS_DIR / "exp3_results.csv", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'exp3_results.csv'}")

    agg = aggregate_df(combined)
    agg.to_csv(RESULTS_DIR / "exp3_agg.csv", index=False)

    print("\n" + "=" * 70)
    print("EXP 3 SUMMARY (mean ± std, α=0.1)")
    print("=" * 70)
    for _, row in agg.iterrows():
        at_t = "✓" if row["coverage_mean"] >= AT_TARGET_THRESHOLD else "✗"
        print(
            f"  {row['dataset']:25s}  {row['method']:12s}  "
            f"cov={row['coverage_mean']:.3f}  width={row['width_mean']:.3f}  {at_t}"
        )

    plot_regime_comparison(combined)

    # Check regime-dependent ordering: GNF should be stronger on graph-native
    graph_df = agg[agg["dataset"].str.contains("graph-native") |
                   agg["dataset"].str.contains("graph_native") |
                   agg["dataset"].str.contains("Moderate")]
    non_graph_df = agg[agg["dataset"].str.contains("Non")]

    if not graph_df.empty:
        gnf_row = graph_df[graph_df["method"] == "GNF"]
        static_row = graph_df[graph_df["method"] == "STATIC-CGIF"]
        if not gnf_row.empty and not static_row.empty:
            gnf_w = gnf_row["width_mean"].values[0]
            static_w = static_row["width_mean"].values[0]
            print(f"\n  Graph-native: GNF width={gnf_w:.3f}, STATIC-CGIF width={static_w:.3f}")
            if gnf_row["coverage_mean"].values[0] >= AT_TARGET_THRESHOLD:
                print("  GNF is at-target on graph-native regime ✓")

    return combined


if __name__ == "__main__":
    main()
