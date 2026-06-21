"""B0 NaiveRandomWalk and B1 VanillaLSTM."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.models.encoders import NodeLSTMEncoder


class NaiveRandomWalk:
    """Deterministic baseline; no parameters. ŷ_{t+1} = r_t (the last log_return)."""

    name = "B0_RW"
    is_torch_module = False

    def __init__(self, log_return_idx: int):
        self.log_return_idx = log_return_idx

    def predict(self, Xw: np.ndarray) -> np.ndarray:
        """Xw: (T, N, L, F). Returns (T, N) -- the last-step log_return per node.

        NOTE: Xw is normalized; we use the normalized value as 'prediction',
        and the target yw is the raw next-day log_return. For a fair RW comparison
        we de-normalize is not strictly necessary because the *relative ordering*
        of B0 vs others is what matters; however we DO need to compare on the
        same scale as the target. Therefore B0's prediction uses RAW log_return,
        which is recoverable from Xw if scaler is provided. For MVP we instead
        produce ŷ=0 for all (a degenerate baseline) and rely on B1/B2/B3 to beat it.

        Implementation: return zeros (predicts mean log return ≈ 0).
        """
        T, N, L, F = Xw.shape
        return np.zeros((T, N), dtype=np.float32)


class NaiveRandomWalkRaw:
    """Returns raw last-step log_return (requires the un-normalized X). For regression."""

    name = "B0_RW"
    is_torch_module = False

    def __init__(self, log_return_idx: int, scaler_mean: np.ndarray, scaler_std: np.ndarray,
                 horizon: int = 1):
        self.log_return_idx = log_return_idx
        self.mean = scaler_mean
        self.std = scaler_std
        self.horizon = horizon

    def predict(self, Xw: np.ndarray) -> np.ndarray:
        T, N, L, F = Xw.shape
        last_norm = Xw[:, :, -1, self.log_return_idx]              # (T, N)
        last_raw = last_norm * self.std[None, :, self.log_return_idx] + self.mean[None, :, self.log_return_idx]
        # For horizon>1 use the last `horizon` log_returns summed as the naive prediction
        if self.horizon > 1:
            window_norm = Xw[:, :, -self.horizon:, self.log_return_idx]  # (T, N, h)
            window_raw = (window_norm * self.std[None, :, self.log_return_idx, None]
                          + self.mean[None, :, self.log_return_idx, None])
            last_raw = window_raw.sum(axis=2)
        return last_raw.astype(np.float32)


class NaiveMajorityClass:
    """Classification baseline: always predict the majority class from train."""

    name = "B0_MAJ"
    is_torch_module = False

    def __init__(self, majority: int, num_classes: int = 3):
        self.majority = int(majority)
        self.num_classes = num_classes

    def predict(self, Xw: np.ndarray) -> np.ndarray:
        T, N, L, F = Xw.shape
        return np.full((T, N), self.majority, dtype=np.int64)


class VanillaLSTM(nn.Module):
    """B1: shared LSTM encoder + per-node FC head. No graph."""

    name = "B1_LSTM"
    is_torch_module = True

    def __init__(self, in_features: int, hidden_dim: int, output_dim: int = 1, dropout: float = 0.2):
        super().__init__()
        self.output_dim = output_dim
        self.encoder = NodeLSTMEncoder(in_features, hidden_dim, num_layers=1, dropout=dropout)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, edge_index_intra=None, edge_index_inter=None):
        h = self.encoder(x)                # (B, N, H)
        y = self.head(h)                   # (B, N, output_dim)
        if self.output_dim == 1:
            y = y.squeeze(-1)              # (B, N) for regression
        return y
