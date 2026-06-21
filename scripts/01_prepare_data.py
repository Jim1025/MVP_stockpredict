"""End-to-end data preparation: load, align, split, normalize, windowize.

Outputs:
    data/aligned/aligned.npz   -- X, target (un-normalized), dates, node_labels
    data/windows/{train,val,test}.npz -- Xw, yw (normalized), idx
    data/windows/scaler.npz    -- mean, std (per node per feature)
    data/windows/meta.json     -- config snapshot, shapes, node order
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.align import build_aligned, trim_nan_target
from src.data.context import attach_context, load_context, make_node_visibility
from src.data.loader import load_all, resolve_features_root
from src.data.normalize import apply_scaler, fit_scaler
from src.data.splits import time_split
from src.data.task import (
    compute_raw_target,
    fit_classification_threshold,
    make_task,
    materialize_target,
)
from src.data.windowize import windowize
from src.utils.io import ensure_dir, load_pairs, load_yaml, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    pairs = load_pairs(cfg["tickers_config"])
    print(f"Loaded {len(pairs)} TW-ADR pairs")

    external_root = Path(cfg["paths"]["external_data_root"])
    features_root = resolve_features_root(cfg["paths"], resolve, external_root)
    columns = cfg["features"]["columns"]
    adr_lag = cfg["features"]["adr_lag"]
    L = cfg["window"]["L"]

    task = make_task(cfg.get("task") or {"kind": "regression_1d"})
    print(f"Task: kind={task.kind}, horizon={task.horizon}, loss={task.loss_kind}, "
          f"num_classes={task.num_classes}")
    print(f"Features root: {features_root}")

    tw_data, adr_data = load_all(features_root, pairs, columns)
    print(f"TW: {len(tw_data)} tickers, ADR: {len(adr_data)} tickers")

    # build_aligned still computes a placeholder 1-step target; we override via task.
    X, _placeholder_target, dates, node_labels = build_aligned(
        tw_data, adr_data, pairs, columns, adr_lag=adr_lag
    )
    print(f"Aligned shape: X={X.shape}, dates={len(dates)}")

    # Compute raw cumulative-return target for the selected horizon
    lr_idx = columns.index("log_return")
    target_raw = compute_raw_target(X, log_return_idx=lr_idx, task=task)
    print(f"Raw target stats: nan={np.isnan(target_raw).sum()}, "
          f"std={np.nanstd(target_raw):.5f}, mean={np.nanmean(target_raw):.5f}")

    # Trim rows where ANY target is NaN (last `horizon` rows)
    X, target_raw, dates = trim_nan_target(X, target_raw, dates)
    print(f"After trimming NaN-target rows: T={X.shape[0]}, dates {dates.min().date()} .. {dates.max().date()}")

    ctx_cfg = cfg.get("context") or {}
    ctx_columns_added: list[str] = []
    if ctx_cfg.get("enabled"):
        ctx_df, ctx_columns = load_context(
            external_root,
            indices=ctx_cfg["indices"],
            feature_columns=ctx_cfg.get("feature_columns", ["log_return"]),
        )
        node_vis = None
        if ctx_cfg.get("per_market"):
            node_vis = make_node_visibility(
                ctx_cfg["indices"],
                ctx_cfg.get("feature_columns", ["log_return"]),
                K=len(pairs),
            )
            print(f"Per-market visibility ON: visibility (N,F_ctx)={node_vis.shape}")
            print(f"  TW row sample : {node_vis[0].astype(int).tolist()}")
            print(f"  ADR row sample: {node_vis[len(pairs)].astype(int).tolist()}")
        X, ctx_columns_added = attach_context(X, dates, ctx_df, ctx_columns, node_visibility=node_vis)
        print(f"Attached context: +{len(ctx_columns_added)} features -> X={X.shape}")
        print(f"  context cols: {ctx_columns_added}")
    else:
        print("Context disabled in config")

    all_columns = list(columns) + ctx_columns_added

    aligned_dir = ensure_dir(resolve(cfg["paths"]["aligned_dir"]))
    np.savez(
        aligned_dir / "aligned.npz",
        X=X,
        target=target_raw,
        dates=np.array([str(d.date()) for d in dates]),
        node_labels=np.array(node_labels),
    )

    split = time_split(dates, cfg["split"]["train_end"], cfg["split"]["val_end"])
    n_train, n_val, n_test = split.train.sum(), split.val.sum(), split.test.sum()
    print(f"Split sizes: train={n_train}, val={n_val}, test={n_test}")
    assert n_train > 0 and n_val > 0 and n_test > 0, "Empty split"

    X_train = X[split.train]
    mean, std = fit_scaler(X_train)
    Xn = apply_scaler(X, mean, std)
    print(f"Scaler fit on train ONLY (mean.shape={mean.shape})")

    # If classification, fit threshold from train segment of raw_target and discretize
    if task.loss_kind == "ce":
        thr = fit_classification_threshold(target_raw[split.train], task)
        task.threshold_value = thr
        target_final = materialize_target(target_raw, task)
        cls_counts = np.bincount(target_final[split.train].flatten(), minlength=3)
        print(f"Classification threshold (±{task.threshold_sigma}σ_train) = {thr:.5f}")
        print(f"  Train class distribution: down={cls_counts[0]} neutral={cls_counts[1]} up={cls_counts[2]}")
    else:
        target_final = materialize_target(target_raw, task)

    windows_dir = ensure_dir(resolve(cfg["paths"]["windows_dir"]))
    np.savez(windows_dir / "scaler.npz", mean=mean, std=std)

    splits_named = {"train": split.train, "val": split.val, "test": split.test}
    shapes = {}
    for name, m in splits_named.items():
        Xw, yw, idx = windowize(Xn, target_final, m, L=L)
        np.savez(windows_dir / f"{name}.npz", Xw=Xw, yw=yw, idx=idx)
        shapes[name] = list(Xw.shape)
        print(f"  {name}: Xw={Xw.shape}, yw={yw.shape} dtype={yw.dtype}")

    meta = {
        "columns": columns,
        "context_columns": ctx_columns_added,
        "all_columns": all_columns,
        "adr_lag": adr_lag,
        "L": L,
        "node_labels": node_labels,
        "split": {"train_end": cfg["split"]["train_end"], "val_end": cfg["split"]["val_end"]},
        "shapes": shapes,
        "n_nodes_tw": len(pairs),
        "n_nodes_adr": len(pairs),
        "task": {
            "kind": task.kind,
            "horizon": task.horizon,
            "loss_kind": task.loss_kind,
            "num_classes": task.num_classes,
            "threshold_value": task.threshold_value,
        },
    }
    (windows_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved meta.json")


if __name__ == "__main__":
    main()
