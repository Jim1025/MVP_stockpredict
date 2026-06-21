"""Comparison plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def bar_compare(agg: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ["MAE", "MSE", "RMSE"]):
        mean = agg[f"{metric}_mean"].values
        std = agg[f"{metric}_std"].fillna(0).values
        models = agg["model"].values
        ax.bar(models, mean, yerr=std, capsize=4)
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=30)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
    fig.suptitle("Model Comparison (TW nodes, mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def alpha_history(alpha_hist: list[list[float]], out_path: Path) -> None:
    if not alpha_hist:
        return
    arr = np.array(alpha_hist)  # (epochs, 2)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(arr[:, 0], label="alpha_intra")
    ax.plot(arr[:, 1], label="alpha_inter")
    ax.set_xlabel("epoch")
    ax.set_ylabel("CGAT alpha (softmax)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.set_title("CGAT attention weights over training")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def correlation_heatmap(C: np.ndarray, node_labels: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(node_labels)))
    ax.set_yticks(range(len(node_labels)))
    ax.set_xticklabels(node_labels, rotation=90, fontsize=7)
    ax.set_yticklabels(node_labels, fontsize=7)
    fig.colorbar(im, ax=ax)
    ax.set_title("Train-region log_return correlations")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def pred_vs_actual(
    dates,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    node_idx: int,
    node_label: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(dates, y_true[:, node_idx], label="actual", lw=1.0)
    ax.plot(dates, y_pred[:, node_idx], label="pred", lw=1.0, alpha=0.8)
    ax.set_title(f"{node_label} -- actual vs predicted log_return")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
