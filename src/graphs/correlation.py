"""Pearson correlation on log_return, using train rows only."""
from __future__ import annotations

import numpy as np


def train_corr(X: np.ndarray, train_mask: np.ndarray, log_return_idx: int) -> np.ndarray:
    """X: (T, N, F) normalized OR not (Pearson invariant to linear scale).
    Returns (N, N) correlation matrix.
    """
    series = X[train_mask, :, log_return_idx]  # (T_train, N)
    # Replace any residual NaN with 0 to avoid corrcoef errors
    series = np.nan_to_num(series, nan=0.0)
    C = np.corrcoef(series, rowvar=False)
    return C.astype(np.float32)
