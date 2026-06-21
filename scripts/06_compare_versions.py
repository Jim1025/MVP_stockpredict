"""Three-way comparison: v1.0 vs v1.5 vs v2.0.

Reads results from:
    results/v1_0/comparison.csv   (no context, SimpleCGAT, H=32, 50 epochs)
    results/v1_5/comparison.csv   (broadcast context, SimpleCGAT, H=32, 50 epochs)
    results/comparison.csv        (current = v2.0)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.io import ensure_dir, load_yaml, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    results_dir = resolve(cfg["paths"]["results_dir"])
    figs_dir = ensure_dir(resolve(cfg["paths"]["figs_dir"]))

    versions = {
        "v1.0": results_dir / "v1_0" / "comparison.csv",
        "v1.5": results_dir / "v1_5" / "comparison.csv",
        "v2.0": results_dir / "v2_0" / "comparison.csv",
        "v3.0_reg5d": results_dir / "v3_0_reg5d" / "comparison.csv",
        "v3.0_cls": results_dir / "v3_0_cls" / "comparison.csv",
    }
    for v, p in versions.items():
        if not p.exists():
            print(f"WARN: {v} missing at {p}")

    dfs = {v: pd.read_csv(p) for v, p in versions.items() if p.exists()}

    # Per-version detect: regression (has MSE_mean) vs classification (has accuracy_mean)
    def metric_col(df: pd.DataFrame) -> str:
        for cand in ["MSE_mean", "accuracy_mean"]:
            if cand in df.columns:
                return cand
        return df.columns[1]

    # Common model rows across all versions
    print("=== Multi-version comparison (primary metric per version) ===\n")
    models_all = set()
    for df in dfs.values():
        models_all.update(df["model"].tolist())

    order = [
        "B0_RW", "B1_LSTM", "B2_IntraGNN",
        "B3_Inter_corr", "B3_Inter_pair", "B3_Inter_union",
        "B3v2_Inter_corr", "B3v2_Inter_pair", "B3v2_Inter_union",
    ]
    order = [m for m in order if m in models_all]

    print(f"{'Model':<22s} " + "  ".join(f"{v:<26s}" for v in dfs))
    print("-" * (24 + 28 * len(dfs)))
    for m in order:
        row = f"{m:<22s} "
        for v, df in dfs.items():
            if m in df["model"].values:
                r = df[df["model"] == m].iloc[0]
                pcol = metric_col(df).replace("_mean", "")
                mean = r[f"{pcol}_mean"]
                std = r[f"{pcol}_std"]
                std_str = f"{std:.1e}" if not pd.isna(std) else "—"
                row += f"{pcol[:3]}={mean:.5f} ± {std_str}   "
            else:
                row += f"{'—':<26s}   "
        print(row)

    # 3-way bar chart per metric
    metrics = ["MAE", "MSE", "RMSE"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    x = np.arange(len(order))
    w = 0.27
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for ax, met in zip(axes, metrics):
        for i, (v, df) in enumerate(dfs.items()):
            means, stds = [], []
            for m in order:
                if m in df["model"].values:
                    r = df[df["model"] == m].iloc[0]
                    means.append(r[f"{met}_mean"])
                    stds.append(r[f"{met}_std"] if not pd.isna(r[f"{met}_std"]) else 0)
                else:
                    means.append(np.nan)
                    stds.append(0)
            offset = (i - (len(dfs) - 1) / 2) * w
            ax.bar(x + offset, means, w, yerr=stds, capsize=3, label=v, color=colors[i])
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=35, ha="right", fontsize=9)
        ax.set_title(met)
        ax.legend(fontsize=9)
    fig.suptitle("v1.0 (no ctx) → v1.5 (broadcast ctx) → v2.0 (per-market ctx + PerNodeCGAT + H=64)")
    fig.tight_layout()
    out = figs_dir / "v1_v15_v20_compare.png"
    fig.savefig(out, dpi=120)
    print(f"\nSaved {out}")

    # Per-version best B3
    print("\n=== Best B3 family in each version ===")
    for v, df in dfs.items():
        b3 = df[df["model"].str.startswith("B3")]
        if len(b3):
            best = b3.sort_values("MSE_mean").iloc[0]
            print(f"  {v}: {best['model']:<22s} MSE={best['MSE_mean']:.6f}")


if __name__ == "__main__":
    main()
