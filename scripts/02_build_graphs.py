"""Build and save the four graphs (intra_tw, intra_adr, inter_corr, inter_pair).

Reads aligned features + train mask, computes Pearson on train log_return,
applies thresholds, saves edge_indices to data/windows/graphs.pt.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.splits import time_split
from src.graphs.build import (
    build_inter_corr,
    build_inter_pair,
    build_intra,
    graph_stats,
    merge_edges,
)
from src.graphs.correlation import train_corr
from src.utils.io import ensure_dir, load_yaml, resolve

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--theta-intra", type=float, default=None)
    ap.add_argument("--theta-inter", type=float, default=None)
    ap.add_argument("--output", type=str, default="graphs.pt")
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    theta_intra = args.theta_intra if args.theta_intra is not None else cfg["graph"]["theta_intra"]
    theta_inter = args.theta_inter if args.theta_inter is not None else cfg["graph"]["theta_inter"]
    use_abs = cfg["graph"]["use_abs_corr"]
    topk_fb = cfg["graph"]["intra_topk_fallback"]

    aligned_dir = resolve(cfg["paths"]["aligned_dir"])
    windows_dir = ensure_dir(resolve(cfg["paths"]["windows_dir"]))

    aligned = np.load(aligned_dir / "aligned.npz", allow_pickle=True)
    X = aligned["X"]
    dates = pd.DatetimeIndex(aligned["dates"])
    node_labels = aligned["node_labels"].tolist()

    columns = cfg["features"]["columns"]
    lr_idx = columns.index("log_return")
    K = len(node_labels) // 2
    N = len(node_labels)
    tw_slice = slice(0, K)
    adr_slice = slice(K, 2 * K)

    split = time_split(dates, cfg["split"]["train_end"], cfg["split"]["val_end"])
    C = train_corr(X, split.train, lr_idx)
    print(f"Train-only correlation matrix shape={C.shape}")
    print("\n--- Graph stats ---")

    intra_tw = build_intra(C, tw_slice, theta_intra, use_abs=use_abs, topk_fallback=topk_fb)
    intra_adr = build_intra(C, adr_slice, theta_intra, use_abs=use_abs, topk_fallback=topk_fb)
    edge_intra = merge_edges(intra_tw, intra_adr)
    inter_corr = build_inter_corr(C, tw_slice, adr_slice, theta_inter, use_abs=use_abs)
    inter_pair = build_inter_pair(K, N)
    inter_union = merge_edges(inter_corr, inter_pair)

    stats = []
    stats.append(graph_stats(intra_tw, N, "intra_tw"))
    stats.append(graph_stats(intra_adr, N, "intra_adr"))
    stats.append(graph_stats(edge_intra, N, "intra_combined"))
    stats.append(graph_stats(inter_corr, N, "inter_corr"))
    stats.append(graph_stats(inter_pair, N, "inter_pair"))
    stats.append(graph_stats(inter_union, N, "inter_union"))

    out_path = windows_dir / args.output
    torch.save(
        {
            "N": N,
            "K": K,
            "node_labels": node_labels,
            "C": C,
            "theta_intra": theta_intra,
            "theta_inter": theta_inter,
            "edge_intra": edge_intra,
            "edge_intra_tw": intra_tw,
            "edge_intra_adr": intra_adr,
            "edge_inter_corr": inter_corr,
            "edge_inter_pair": inter_pair,
            "edge_inter_union": inter_union,
            "stats": stats,
        },
        out_path,
    )
    print(f"\nSaved graphs to {out_path}")

    (windows_dir / "graph_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
