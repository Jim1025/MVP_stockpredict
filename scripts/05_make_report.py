"""Render headline figures from results/comparison.csv and per_seed details."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.plot import bar_compare, correlation_heatmap
from src.utils.io import ensure_dir, load_yaml, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    results_dir = resolve(cfg["paths"]["results_dir"])
    figs_dir = ensure_dir(resolve(cfg["paths"]["figs_dir"]))
    windows_dir = resolve(cfg["paths"]["windows_dir"])

    comp_path = results_dir / "comparison.csv"
    if not comp_path.exists():
        raise SystemExit(f"{comp_path} not found - run 03_train_all.py first")
    agg = pd.read_csv(comp_path)
    print(agg.to_string(index=False))
    bar_compare(agg, figs_dir / "bar_compare.png")
    print(f"saved {figs_dir / 'bar_compare.png'}")

    graphs = torch.load(windows_dir / "graphs.pt", weights_only=False)
    C = graphs["C"]
    node_labels = graphs["node_labels"]
    correlation_heatmap(C, node_labels, figs_dir / "correlation_heatmap.png")
    print(f"saved {figs_dir / 'correlation_heatmap.png'}")

    # Hypothesis check
    by_model = agg.set_index("model")["MSE_mean"].to_dict()
    print("\n=== Hypothesis (lower MSE better) ===")
    for m, v in sorted(by_model.items(), key=lambda kv: kv[1]):
        print(f"  {m:25s} MSE={v:.6f}")
    b3_best = min((v for k, v in by_model.items() if k.startswith("B3_")), default=None)
    if "B2_IntraGNN" in by_model and "B1_LSTM" in by_model and b3_best is not None:
        ok = (b3_best <= by_model["B2_IntraGNN"]) and (by_model["B2_IntraGNN"] <= by_model["B1_LSTM"])
        print(f"\nH1 (B3 ≤ B2 ≤ B1): {'YES' if ok else 'NO'}")


if __name__ == "__main__":
    main()
