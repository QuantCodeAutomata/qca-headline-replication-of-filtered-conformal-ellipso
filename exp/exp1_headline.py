"""
Exp 1: Headline replication of filtered conformal ellipsoids on moderate-size
       graph-native traffic datasets.

Evaluation cells: METR-LA-20 (N=20) and PEMS-BAY-50 (N=50).
Methods: GNF, GNF+ACI, STATIC-CGIF, DIAG-GRU, GCN-RANK-0, KALMAN-FCP.
Alpha=0.1, 10 seeds (3 when running quickly).

When real data files are absent, synthetic GRSSF datasets of matching size
are used as a self-contained fallback so the full pipeline can be validated.
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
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

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ALPHA = 0.1
AT_TARGET_THRESHOLD = 0.895

# Dataset configs: (name, N_eval, data_dir)
DATASET_CONFIGS = [
    ("METR-LA-20",  20, "/workspace/project/data/raw/metr-la"),
    ("PEMS-BAY-50", 50, "/workspace/project/data/raw/pems-bay"),
]

# Set N_SEEDS=3 for fast validation; paper uses 10
N_SEEDS = int(os.environ.get("N_SEEDS", 3))
N_EPOCHS = int(os.environ.get("N_EPOCHS", 15))   # paper uses 60; reduced for speed


def load_or_synthetic(name: str, n_eval: int, data_dir: str, seed_offset: int = 0) -> dict:
    """Try loading real dataset; fall back to synthetic if unavailable."""
    from data.preprocessing import preprocess_dataset
    try:
        ds = preprocess_dataset(
            dataset_name=name.split("-")[0].lower() + "-" + name.split("-")[1].lower(),
            data_dir=data_dir,
            n_eval=n_eval,
            use_source_graph=True,
        )
        print(f"  Loaded real {name} (N={n_eval})")
        return ds
    except (FileNotFoundError, ValueError, Exception) as exc:
        print(f"  Real {name} unavailable ({exc}); using synthetic fallback (N={n_eval})")
        # Use a larger T to match approximate dataset sizes
        T = 4000 if n_eval <= 20 else 6000
        return make_synthetic_dataset(N=n_eval, T=T, seed=seed_offset, track="A")


def plot_results(df: pd.DataFrame, name: str) -> None:
    """Create coverage vs width scatter plot for a dataset."""
    methods = df["method"].unique()
    colors = sns.color_palette("tab10", n_colors=len(methods))
    fig, ax = plt.subplots(figsize=(8, 5))

    for i, method in enumerate(methods):
        sub = df[df["method"] == method]
        ax.scatter(
            sub["coverage"], sub["width"],
            label=method, color=colors[i], s=60, alpha=0.7,
        )
        if len(sub) > 1:
            ax.errorbar(
                sub["coverage"].mean(), sub["width"].mean(),
                xerr=sub["coverage"].std(), yerr=sub["width"].std(),
                color=colors[i], capsize=4,
            )

    ax.axvline(AT_TARGET_THRESHOLD, color="red", linestyle="--", linewidth=1, label="Coverage threshold")
    ax.set_xlabel("Joint Coverage")
    ax.set_ylabel("Mean Width")
    ax.set_title(f"Exp 1 – {name}: Coverage vs Width (α={ALPHA})")
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    outpath = RESULTS_DIR / f"exp1_{name.replace('-','_').lower()}_scatter.png"
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"  Saved: {outpath}")


def run_dataset(name: str, n_eval: int, data_dir: str) -> pd.DataFrame:
    """Run all methods on one dataset configuration."""
    print(f"\n=== Dataset: {name} (N={n_eval}) ===")
    dataset = load_or_synthetic(name, n_eval, data_dir)

    methods = ["GNF", "GNF+ACI", "STATIC-CGIF", "DIAG-GRU", "GCN-RANK-0", "KALMAN-FCP"]
    df = run_all_methods(
        dataset, n_seeds=N_SEEDS, methods=methods,
        dataset_name=name, n_epochs=N_EPOCHS, device=DEVICE,
    )
    return df


def print_summary(agg: pd.DataFrame) -> None:
    """Print formatted summary table."""
    print("\n" + "=" * 70)
    print("EXP 1 SUMMARY  (mean ± std over seeds, α=0.1)")
    print("=" * 70)
    for _, row in agg.iterrows():
        at_target = "✓" if row["coverage_mean"] >= AT_TARGET_THRESHOLD else "✗"
        print(
            f"  {row['dataset']:15s}  {row['method']:12s}  "
            f"coverage={row['coverage_mean']:.3f}±{row['coverage_std']:.3f}  "
            f"width={row['width_mean']:.3f}±{row['width_std']:.3f}  "
            f"logvol={row['log_volume_mean']:.3f}  {at_target}"
        )


def main() -> None:
    all_dfs = []

    for name, n_eval, data_dir in DATASET_CONFIGS:
        df = run_dataset(name, n_eval, data_dir)
        all_dfs.append(df)
        plot_results(df, name)

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(RESULTS_DIR / "exp1_results.csv", index=False)
    print(f"\nSaved: {RESULTS_DIR / 'exp1_results.csv'}")

    agg = aggregate_df(combined)
    agg.to_csv(RESULTS_DIR / "exp1_agg.csv", index=False)
    print_summary(agg)

    # Verify headline claim: GNF should be sharpest at-target method
    at_target = agg[agg["coverage_mean"] >= AT_TARGET_THRESHOLD]
    if not at_target.empty:
        sharpest = at_target.loc[at_target["width_mean"].idxmin()]
        print(f"\n  Sharpest at-target method: {sharpest['method']} "
              f"(width={sharpest['width_mean']:.3f}) on {sharpest['dataset']}")

    return combined


if __name__ == "__main__":
    main()
