"""Dataset wrapping (Xw, yw) numpy arrays for batched training."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    def __init__(self, Xw: np.ndarray, yw: np.ndarray):
        self.X = torch.from_numpy(Xw).float()    # (T, N, L, F)
        self.y = torch.from_numpy(yw).float()    # (T, N)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]
