"""Align TW + ADR into a single (T, N, F) tensor on common trading dates.

Look-ahead handling: at TW trading day t we know TW(t) close but not ADR(t)
close (US market closes after TW). So ADR feature at index t = ADR(t-1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.io import Pair


def build_aligned(
    tw_data: dict[str, pd.DataFrame],
    adr_data: dict[str, pd.DataFrame],
    pairs: list[Pair],
    columns: list[str],
    adr_lag: int = 1,
):
    """
    Returns:
        X: (T, N=2*len(pairs), F) float32
           node order: TW p0, TW p1, ..., ADR p0, ADR p1, ...
        target: (T, N) float32 -- next-day log_return per node
                (NaN where target undefined; trimmed by caller)
        dates: (T,) pd.DatetimeIndex
        node_labels: list[str] length N
    """
    # 1. common trading dates = intersection of all TW + ADR(shifted) indices
    indices = [df.index for df in tw_data.values()]
    shifted_adr = {k: df.shift(adr_lag).dropna(how="all") for k, df in adr_data.items()}
    indices += [df.index for df in shifted_adr.values()]
    common = indices[0]
    for ix in indices[1:]:
        common = common.intersection(ix)
    common = common.sort_values()
    if len(common) == 0:
        raise RuntimeError("No common trading dates between TW and ADR(lagged)")

    F = len(columns)
    N = 2 * len(pairs)
    T = len(common)
    X = np.zeros((T, N, F), dtype=np.float32)
    target = np.full((T, N), np.nan, dtype=np.float32)

    # Build feature matrix
    for j, p in enumerate(pairs):
        tw_df = tw_data[p.tw].reindex(common)
        X[:, j, :] = tw_df[columns].to_numpy(dtype=np.float32)
    for j, p in enumerate(pairs):
        adr_df = shifted_adr[p.adr].reindex(common)
        X[:, len(pairs) + j, :] = adr_df[columns].to_numpy(dtype=np.float32)

    # Build target: next-day log_return for each node
    # Note: target for ADR nodes uses ADR's own log_return (unshifted) at t,
    # because predicting ADR's t+1 return is the symmetric task.
    # But MVP only computes loss on TW nodes; we still keep ADR targets.
    target_idx = common  # we predict r_{t+1}
    next_idx = target_idx + pd.tseries.offsets.BDay(1)  # not used, just for clarity

    log_return_col = "log_return"
    if log_return_col not in columns:
        raise ValueError("'log_return' must be in features.columns to derive target")
    lr_pos = columns.index(log_return_col)

    # TW target: TW's next-day log_return on TW's own next trading day after t
    # Practical implementation: shift the aligned feature backward by 1, take log_return
    # The "next-day" target for an aligned row t is the log_return at the *next* row
    # in the aligned series. Last row has no target -> NaN.
    target[:-1, :] = X[1:, :, lr_pos]
    # last row stays NaN
    return X, target, common, _node_labels(pairs)


def _node_labels(pairs: list[Pair]) -> list[str]:
    return [f"TW:{p.tw}" for p in pairs] + [f"ADR:{p.adr}" for p in pairs]


def trim_nan_target(X: np.ndarray, target: np.ndarray, dates: pd.DatetimeIndex):
    """Drop rows where target is NaN for any node we care about."""
    mask = ~np.isnan(target).any(axis=1)
    return X[mask], target[mask], dates[mask]
