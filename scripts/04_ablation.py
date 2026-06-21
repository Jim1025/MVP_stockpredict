"""Theta sensitivity ablation: rebuild graphs at multiple thresholds and rerun B3_Inter_union.

Cheap version: single seed per setting (defaults to seed 0). For headline numbers use 03.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
from src.models.meig import InterIntraGNN, IntraOnlyGNN
from src.train.dataset import WindowDataset
from src.train.loop import TrainConfig, train_torch_model
from src.utils.io import ensure_dir, load_yaml, resolve
from src.utils.seed import seed_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    windows_dir = resolve(cfg["paths"]["windows_dir"])
    aligned_dir = resolve(cfg["paths"]["aligned_dir"])
    results_dir = ensure_dir(resolve(cfg["paths"]["results_dir"]))

    aligned = np.load(aligned_dir / "aligned.npz", allow_pickle=True)
    X = aligned["X"]
    dates = pd.DatetimeIndex(aligned["dates"])
    node_labels = aligned["node_labels"].tolist()
    K = len(node_labels) // 2
    N = len(node_labels)

    columns = cfg["features"]["columns"]
    lr_idx = columns.index("log_return")
    split = time_split(dates, cfg["split"]["train_end"], cfg["split"]["val_end"])
    C = train_corr(X, split.train, lr_idx)

    train_np = np.load(windows_dir / "train.npz")
    val_np = np.load(windows_dir / "val.npz")
    test_np = np.load(windows_dir / "test.npz")
    train_ds = WindowDataset(train_np["Xw"], train_np["yw"])
    val_ds = WindowDataset(val_np["Xw"], val_np["yw"])
    test_ds = WindowDataset(test_np["Xw"], test_np["yw"])
    F = train_ds.X.shape[-1]
    H = cfg["model"]["hidden_dim"]

    train_cfg = TrainConfig(
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
        epochs=cfg["train"]["epochs"],
        batch_size=cfg["train"]["batch_size"],
        early_stopping_patience=cfg["train"]["early_stopping_patience"],
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    use_abs = cfg["graph"]["use_abs_corr"]
    topk_fb = cfg["graph"]["intra_topk_fallback"]

    theta_intra_grid = [0.3, 0.4, 0.5, 0.6]
    theta_inter_grid = [0.3, 0.4, 0.5]

    rows = []
    for ti in theta_intra_grid:
        intra_tw = build_intra(C, slice(0, K), ti, use_abs=use_abs, topk_fallback=topk_fb)
        intra_adr = build_intra(C, slice(K, 2 * K), ti, use_abs=use_abs, topk_fallback=topk_fb)
        edge_intra = merge_edges(intra_tw, intra_adr)
        for te in theta_inter_grid:
            inter_corr = build_inter_corr(C, slice(0, K), slice(K, 2 * K), te, use_abs=use_abs)
            inter_pair = build_inter_pair(K, N)
            inter_union = merge_edges(inter_corr, inter_pair)

            for inter_kind, edge_inter in [
                ("corr", inter_corr),
                ("pair", inter_pair),
                ("union", inter_union),
            ]:
                seed_all(args.seed)
                model = InterIntraGNN(F, H,
                                       lstm_dropout=cfg["model"]["lstm_dropout"],
                                       gnn_dropout=cfg["model"]["gnn_dropout"])
                result = train_torch_model(
                    model, train_ds, val_ds, test_ds,
                    edge_intra, edge_inter, K, train_cfg,
                )
                tm = result.test_metrics
                rows.append({
                    "theta_intra": ti, "theta_inter": te, "inter": inter_kind,
                    "n_edges_intra": int(edge_intra.shape[1]),
                    "n_edges_inter": int(edge_inter.shape[1]),
                    "MAE": tm["MAE"], "MSE": tm["MSE"], "RMSE": tm["RMSE"],
                })
                print(f"  ti={ti} te={te} {inter_kind:5s} -> MAE={tm['MAE']:.5f} MSE={tm['MSE']:.6f}")

    df = pd.DataFrame(rows).sort_values("MSE")
    df.to_csv(results_dir / "ablation.csv", index=False)
    print(f"\nSaved ablation.csv with {len(df)} rows. Best by MSE:")
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
