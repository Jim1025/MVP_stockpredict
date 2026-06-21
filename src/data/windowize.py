"""Sliding window construction.

Inputs:
    X:      (T, N, F)
    target: (T, N)  -- target at time t is the (already shifted) prediction signal.
                       float for regression, int64 class label for classification.
    mask:   (T,)    boolean (e.g., train/val/test mask)

Outputs (for a given split):
    Xw: (T_w, N, L, F)  float32
    yw: (T_w, N)        same dtype as `target`
"""
from __future__ import annotations

import numpy as np


def windowize(X: np.ndarray, target: np.ndarray, mask: np.ndarray, L: int):
    T = X.shape[0]
    is_float_target = np.issubdtype(target.dtype, np.floating)
    valid_t = []
    for t in range(L - 1, T):
        if not mask[t]:
            continue
        if not mask[t - L + 1 : t + 1].all():
            continue
        if is_float_target and np.isnan(target[t]).any():
            continue
        valid_t.append(t)

    if not valid_t:
        return (
            np.zeros((0, X.shape[1], L, X.shape[2]), dtype=np.float32),
            np.zeros((0, X.shape[1]), dtype=target.dtype),
            np.array([], dtype=np.int64),
        )

    valid_t_arr = np.array(valid_t, dtype=np.int64)
    Xw = np.stack([X[t - L + 1 : t + 1] for t in valid_t_arr], axis=0)
    Xw = Xw.transpose(0, 2, 1, 3).astype(np.float32)
    yw = np.stack([target[t] for t in valid_t_arr], axis=0).astype(target.dtype)
    return Xw, yw, valid_t_arr
