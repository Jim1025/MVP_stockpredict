"""Task specification: encapsulate target computation, loss kind, output dim, and metrics
into a single object so the rest of the pipeline (model / training / evaluation) can stay
task-agnostic.

Three task kinds (chosen via configs/base.yaml `task.kind`):

    regression_1d      : target = log_return at t+1     (legacy)
    regression_5d      : target = cumulative log_return over t+1..t+5
    classification_3way: target = sign of regression_5d with ±0.5σ_train threshold
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


LossKind = Literal["mse", "ce"]


@dataclass
class TaskSpec:
    kind: str                  # "regression_1d" / "regression_5d" / "classification_3way"
    horizon: int               # how many future days the target spans
    loss_kind: LossKind        # "mse" or "ce"
    num_classes: int = 1       # 1 for regression, 3 for 3-class
    threshold_sigma: float = 0.5  # only used for classification: ±0.5σ_train banding

    # Derived later (after seeing training data)
    threshold_value: float | None = None     # raw threshold magnitude (per-node or shared)

    @property
    def output_dim(self) -> int:
        """FC head output dim per node."""
        return self.num_classes


def make_task(cfg_task: dict) -> TaskSpec:
    kind = cfg_task.get("kind", "regression_1d")
    if kind == "regression_1d":
        return TaskSpec(kind=kind, horizon=1, loss_kind="mse", num_classes=1)
    if kind == "regression_5d":
        h = int(cfg_task.get("horizon", 5))
        return TaskSpec(kind=kind, horizon=h, loss_kind="mse", num_classes=1)
    if kind == "classification_3way":
        h = int(cfg_task.get("horizon", 5))
        thr = float(cfg_task.get("direction_threshold_sigma", 0.5))
        return TaskSpec(kind=kind, horizon=h, loss_kind="ce", num_classes=3, threshold_sigma=thr)
    raise ValueError(f"Unknown task kind: {kind}")


def compute_raw_target(X: np.ndarray, log_return_idx: int, task: TaskSpec) -> np.ndarray:
    """Given aligned (T, N, F) features (un-windowed), compute the raw scalar target signal
    for each (t, n): cumulative log_return over t+1..t+horizon. Last `horizon` rows -> NaN.

    Returns (T, N) float32.
    """
    T, N, F = X.shape
    lr = X[:, :, log_return_idx]                        # (T, N)
    raw = np.full((T, N), np.nan, dtype=np.float32)
    H = task.horizon
    if H == 1:
        raw[:-1] = lr[1:]
    else:
        # cumulative sum of log returns over t+1..t+H (= log(P_{t+H}/P_t))
        # but since we only have one period log_returns, use a rolling forward sum
        for t in range(T - H):
            raw[t] = lr[t + 1 : t + 1 + H].sum(axis=0)
    return raw


def fit_classification_threshold(raw_train: np.ndarray, task: TaskSpec) -> float:
    """Compute the threshold magnitude from training-set targets.
    Defaults to ±sigma * train_std (per-node aggregated)."""
    train_std = np.nanstd(raw_train.flatten())
    return float(task.threshold_sigma * train_std)


def discretize(raw: np.ndarray, threshold_value: float) -> np.ndarray:
    """Convert continuous raw target to {0=down, 1=neutral, 2=up} given ±threshold band."""
    out = np.full(raw.shape, 1, dtype=np.int64)   # neutral default
    out[raw > threshold_value] = 2                # up
    out[raw < -threshold_value] = 0               # down
    # propagate NaN-ness: keep neutral if NaN, but caller should mask NaN rows out
    return out


def materialize_target(raw: np.ndarray, task: TaskSpec) -> np.ndarray:
    """Final target tensor (T, N) — float32 for regression, int64 for classification."""
    if task.loss_kind == "mse":
        return raw.astype(np.float32)
    assert task.threshold_value is not None, "must call fit_classification_threshold first"
    return discretize(raw, task.threshold_value)
