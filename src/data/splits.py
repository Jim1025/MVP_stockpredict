"""Time-based train/val/test split."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SplitIdx:
    train: np.ndarray  # boolean mask
    val: np.ndarray
    test: np.ndarray


def time_split(dates: pd.DatetimeIndex, train_end: str, val_end: str) -> SplitIdx:
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    train_mask = dates <= train_end_ts
    val_mask = (dates > train_end_ts) & (dates <= val_end_ts)
    test_mask = dates > val_end_ts
    return SplitIdx(train=train_mask, val=val_mask, test=test_mask)
