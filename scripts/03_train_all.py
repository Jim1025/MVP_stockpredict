"""Train B0/B1/B2/B3* across multiple seeds, save per-seed metrics + comparison CSV."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.task import make_task
from src.eval.compare import aggregate_runs
from src.eval.plot import alpha_history as plot_alpha_history
from src.models.baselines import NaiveMajorityClass, NaiveRandomWalkRaw, VanillaLSTM
from src.models.meig import InterIntraGNN, InterIntraGNNv2, IntraOnlyGNN
from src.train.dataset import WindowDataset
from src.train.loop import TrainConfig, evaluate_naive, train_torch_model
from src.utils.io import ensure_dir, load_yaml, resolve
from src.utils.seed import seed_all


def load_windows(windows_dir: Path):
    train = np.load(windows_dir / "train.npz")
    val = np.load(windows_dir / "val.npz")
    test = np.load(windows_dir / "test.npz")
    scaler = np.load(windows_dir / "scaler.npz")
    return {
        "train": WindowDataset(train["Xw"], train["yw"]),
        "val": WindowDataset(val["Xw"], val["yw"]),
        "test": WindowDataset(test["Xw"], test["yw"]),
        "scaler_mean": scaler["mean"],
        "scaler_std": scaler["std"],
    }


def load_graphs(windows_dir: Path):
    g = torch.load(windows_dir / "graphs.pt", weights_only=False)
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", default=None, help="comma-separated overrides")
    ap.add_argument("--models", default=None, help="comma-separated overrides")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    seeds = (
        [int(s) for s in args.seeds.split(",")]
        if args.seeds
        else cfg["experiment"]["seeds"]
    )
    model_names = (
        args.models.split(",") if args.models else cfg["experiment"]["models"]
    )

    windows_dir = resolve(cfg["paths"]["windows_dir"])
    results_dir = ensure_dir(resolve(cfg["paths"]["results_dir"]))
    figs_dir = ensure_dir(resolve(cfg["paths"]["figs_dir"]))
    ckpt_dir = ensure_dir(resolve(cfg["paths"]["checkpoints_dir"]))

    data = load_windows(windows_dir)
    graphs = load_graphs(windows_dir)
    N, K = graphs["N"], graphs["K"]
    F = data["train"].X.shape[-1]

    task = make_task(cfg.get("task") or {"kind": "regression_1d"})
    # If classification, read threshold value from meta so naive baseline matches
    meta = json.loads((windows_dir / "meta.json").read_text())
    task.threshold_value = meta.get("task", {}).get("threshold_value")
    print(f"Task: {task.kind} (horizon={task.horizon}, loss={task.loss_kind}, "
          f"num_classes={task.num_classes})")

    columns = cfg["features"]["columns"]
    lr_idx = columns.index("log_return")

    edge_intra = graphs["edge_intra"]
    inter_variants = {
        "B3_Inter_corr": graphs["edge_inter_corr"],
        "B3_Inter_pair": graphs["edge_inter_pair"],
        "B3_Inter_union": graphs["edge_inter_union"],
    }
    inter_variants_v2 = {
        "B3v2_Inter_corr": graphs["edge_inter_corr"],
        "B3v2_Inter_pair": graphs["edge_inter_pair"],
        "B3v2_Inter_union": graphs["edge_inter_union"],
    }

    H = cfg["model"]["hidden_dim"]
    lstm_dp = cfg["model"]["lstm_dropout"]
    gnn_dp = cfg["model"]["gnn_dropout"]

    model_v2_cfg = cfg.get("model_v2", {})
    H_v2 = model_v2_cfg.get("hidden_dim", 64)
    num_heads = model_v2_cfg.get("num_heads", 4)
    lstm_dp_v2 = model_v2_cfg.get("lstm_dropout", lstm_dp)
    gnn_dp_v2 = model_v2_cfg.get("gnn_dropout", gnn_dp)

    epochs = args.epochs if args.epochs else cfg["train"]["epochs"]
    train_cfg = TrainConfig(
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
        epochs=epochs,
        batch_size=cfg["train"]["batch_size"],
        early_stopping_patience=cfg["train"]["early_stopping_patience"],
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    train_v2_cfg_raw = cfg.get("train_v2", {})
    train_v2_cfg = TrainConfig(
        lr=train_v2_cfg_raw.get("lr", train_cfg.lr),
        weight_decay=train_v2_cfg_raw.get("weight_decay", train_cfg.weight_decay),
        epochs=args.epochs if args.epochs else train_v2_cfg_raw.get("epochs", train_cfg.epochs),
        batch_size=train_v2_cfg_raw.get("batch_size", train_cfg.batch_size),
        early_stopping_patience=train_v2_cfg_raw.get("early_stopping_patience", train_cfg.early_stopping_patience),
        device=train_cfg.device,
    )
    print(f"Training device: {train_cfg.device}")
    print(f"  v1 capacity: H={H}, epochs={train_cfg.epochs}")
    print(f"  v2 capacity: H={H_v2}, heads={num_heads}, epochs={train_v2_cfg.epochs}")

    runs = []
    detail_dir = ensure_dir(results_dir / "per_seed")

    for name in model_names:
        print(f"\n=== Model: {name} ===")
        for seed in seeds:
            seed_all(seed)
            tag = f"{name}_seed{seed}"
            print(f"  seed={seed}")

            if name == "B0_RW":
                if task.loss_kind == "ce":
                    # majority class from train yw
                    train_y = data["train"].y.numpy()
                    counts = np.bincount(train_y[:, :K].flatten().astype(np.int64),
                                          minlength=task.num_classes)
                    majority = int(counts.argmax())
                    print(f"    majority class for B0: {majority} (counts={counts.tolist()})")
                    naive = NaiveMajorityClass(majority, num_classes=task.num_classes)
                else:
                    naive = NaiveRandomWalkRaw(lr_idx, data["scaler_mean"], data["scaler_std"],
                                                  horizon=task.horizon)
                result = evaluate_naive(naive, data["test"], K, task)
            elif name == "B1_LSTM":
                model = VanillaLSTM(F, H, output_dim=task.output_dim, dropout=lstm_dp)
                result = train_torch_model(
                    model, data["train"], data["val"], data["test"],
                    None, None, K, train_cfg, task,
                )
            elif name == "B2_IntraGNN":
                model = IntraOnlyGNN(F, H, output_dim=task.output_dim,
                                       lstm_dropout=lstm_dp, gnn_dropout=gnn_dp)
                result = train_torch_model(
                    model, data["train"], data["val"], data["test"],
                    edge_intra, None, K, train_cfg, task,
                )
            elif name in inter_variants:
                model = InterIntraGNN(F, H, output_dim=task.output_dim,
                                        lstm_dropout=lstm_dp, gnn_dropout=gnn_dp)
                edge_inter = inter_variants[name]
                alpha_cb = lambda: model.alpha().cpu().tolist()
                result = train_torch_model(
                    model, data["train"], data["val"], data["test"],
                    edge_intra, edge_inter, K, train_cfg, task,
                    alpha_callback=alpha_cb,
                )
                if seed == seeds[0] and result.alpha_history:
                    plot_alpha_history(result.alpha_history, figs_dir / f"cgat_alpha_{name}.png")
            elif name in inter_variants_v2:
                model = InterIntraGNNv2(F, H_v2, output_dim=task.output_dim, num_heads=num_heads,
                                          lstm_dropout=lstm_dp_v2, gnn_dropout=gnn_dp_v2)
                edge_inter = inter_variants_v2[name]
                result = train_torch_model(
                    model, data["train"], data["val"], data["test"],
                    edge_intra, edge_inter, K, train_v2_cfg, task,
                )
                # v2: capture mean alpha per node from a single forward on a val batch
                if seed == seeds[0]:
                    with torch.no_grad():
                        model.eval()
                        Xb, _ = next(iter(torch.utils.data.DataLoader(data["val"], batch_size=8)))
                        Xb = Xb.to(train_v2_cfg.device)
                        _ = model(Xb, edge_intra.to(train_v2_cfg.device),
                                  edge_inter.to(train_v2_cfg.device))
                        mean_alpha = model.mean_alpha_per_node()
                        if mean_alpha is not None:
                            (detail_dir / f"{name}_seed{seed}_mean_alpha.json").write_text(
                                json.dumps({"per_node": mean_alpha.cpu().tolist()}, indent=2)
                            )
            else:
                raise ValueError(f"Unknown model: {name}")

            tm = result.test_metrics
            row = {"model": name, "seed": seed}
            row.update(tm)
            runs.append(row)
            if task.loss_kind == "ce":
                print(f"    test acc={tm['accuracy']:.4f} macroF1={tm['macro_F1']:.4f}")
            else:
                print(f"    test MAE={tm['MAE']:.5f} MSE={tm['MSE']:.6f} RMSE={tm['RMSE']:.5f}")

            (detail_dir / f"{tag}.json").write_text(json.dumps({
                "model": name, "seed": seed,
                "best_val_loss": result.best_val_loss,
                "test_metrics": tm,
                "test_per_node": result.test_per_node,
                "history": result.history,
                "alpha_history": result.alpha_history,
                "primary_metric": result.primary_metric,
            }, indent=2))

    pd.DataFrame(runs).to_csv(results_dir / "runs_raw.csv", index=False)
    metric_keys = ["accuracy", "macro_F1"] if task.loss_kind == "ce" else ["MAE", "MSE", "RMSE"]
    agg = aggregate_runs(runs, results_dir / "comparison.csv", metric_keys=metric_keys)
    print("\n=== Aggregated comparison ===")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
