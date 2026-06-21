"""Regression: MAE/MSE/RMSE. Classification: accuracy + macro-F1. All per-node."""
from __future__ import annotations

import numpy as np


def per_node_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, np.ndarray]:
    """y_*: (T, N) float. Returns dict with arrays of shape (N,)."""
    err = y_pred - y_true
    mae = np.abs(err).mean(axis=0)
    mse = (err ** 2).mean(axis=0)
    rmse = np.sqrt(mse)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse}


def per_node_classification_metrics(
    y_true: np.ndarray, y_pred_class: np.ndarray, num_classes: int = 3
) -> dict[str, np.ndarray]:
    """y_true: (T, N) int, y_pred_class: (T, N) int. Returns per-node accuracy and macro-F1."""
    T, N = y_true.shape
    acc = np.zeros(N, dtype=np.float64)
    f1 = np.zeros(N, dtype=np.float64)
    for n in range(N):
        yt = y_true[:, n]
        yp = y_pred_class[:, n]
        acc[n] = float((yt == yp).mean())
        # macro-F1
        f1_per_class = []
        for c in range(num_classes):
            tp = int(((yp == c) & (yt == c)).sum())
            fp = int(((yp == c) & (yt != c)).sum())
            fn = int(((yp != c) & (yt == c)).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1c = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            f1_per_class.append(f1c)
        f1[n] = float(np.mean(f1_per_class))
    return {"accuracy": acc, "macro_F1": f1}


# Back-compat alias for legacy callers
per_node_metrics = per_node_regression_metrics


def aggregate_metrics(per_node: dict[str, np.ndarray], node_idx_subset: list[int] | None = None) -> dict[str, float]:
    """Average across selected nodes (e.g., TW only)."""
    out = {}
    for k, arr in per_node.items():
        sub = arr[node_idx_subset] if node_idx_subset is not None else arr
        out[k] = float(sub.mean())
    return out
