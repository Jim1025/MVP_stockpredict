"""Per-node per-feature StandardScaler, fit on train only."""
from __future__ import annotations

import numpy as np


def fit_scaler(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X_train: (T, N, F). NaN-tolerant. Returns mean (N, F) and std (N, F)."""
    assert X_train.ndim == 3, f"expected (T,N,F), got {X_train.shape}"
    mean = np.nanmean(X_train, axis=0)
    std = np.nanstd(X_train, axis=0)
    std[std < 1e-8] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def apply_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Normalize and fill any residual NaN with 0 (= mean in standardized space)."""
    Xn = ((X - mean[None]) / std[None]).astype(np.float32)
    Xn = np.nan_to_num(Xn, nan=0.0, posinf=0.0, neginf=0.0)
    return Xn
