"""Load market-index context (global, shared across nodes).

For each index we compute log_return on its own trading calendar, then apply a
per-index lag (0 for TW-side indices that close before/with TW market, 1 for
US-side indices that close after TW market).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _load_one(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["Date"]).set_index("Date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if "Close" not in df.columns:
        raise ValueError(f"{csv_path} missing 'Close'")
    close = df["Close"].astype("float64").replace(0.0, np.nan)
    log_return = np.log(close / close.shift(1))
    return pd.DataFrame({"log_return": log_return.astype("float32")})


def load_context(
    external_root: Path,
    indices: dict[str, dict],          # {INDEX_NAME: {"lag": int, ...}}
    feature_columns: list[str] = ("log_return",),
) -> tuple[pd.DataFrame, list[str]]:
    """Build a Date-indexed DataFrame with one column per (index, feature).

    Returns:
        ctx_df: pd.DataFrame indexed by Date
        col_names: ordered list of context feature column names (length = F_ctx)
    """
    sentiment_dir = external_root / "raw" / "sentiment"
    pieces: list[pd.DataFrame] = []
    col_names: list[str] = []
    for idx_name, cfg in indices.items():
        lag = int(cfg.get("lag", 0))
        per_idx = _load_one(sentiment_dir / f"{idx_name}.csv")
        if lag > 0:
            per_idx = per_idx.shift(lag)
        for feat in feature_columns:
            col = f"ctx_{idx_name}_{feat}"
            piece = per_idx[[feat]].rename(columns={feat: col})
            pieces.append(piece)
            col_names.append(col)
    ctx_df = pd.concat(pieces, axis=1).sort_index()
    return ctx_df, col_names


def attach_context(
    X: np.ndarray,            # (T, N, F)
    dates: pd.DatetimeIndex,  # (T,)
    ctx_df: pd.DataFrame,     # (T_ctx, F_ctx)
    ctx_columns: list[str],
    node_visibility: np.ndarray | None = None,   # (N, F_ctx) bool, optional
) -> tuple[np.ndarray, list[str]]:
    """Reindex ctx_df to `dates`, fill missing days by forward-fill, broadcast over nodes,
    and concat along feature axis.

    If `node_visibility` is given, masked-out (node, ctx-feature) entries are set to 0
    so that node can't 'see' that index.

    Returns:
        X_ext: (T, N, F + F_ctx)
        new_columns: list[str] of just the added column names
    """
    ctx_reindexed = ctx_df.reindex(dates).ffill()
    ctx_arr = ctx_reindexed[ctx_columns].to_numpy(dtype=np.float32)   # (T, F_ctx)
    T, N, _ = X.shape
    F_ctx = ctx_arr.shape[1]
    ctx_broadcast = np.broadcast_to(ctx_arr[:, None, :], (T, N, F_ctx)).copy()  # (T, N, F_ctx)

    if node_visibility is not None:
        assert node_visibility.shape == (N, F_ctx), \
            f"node_visibility shape {node_visibility.shape} != ({N}, {F_ctx})"
        mask = node_visibility[None].astype(np.float32)              # (1, N, F_ctx)
        ctx_broadcast = ctx_broadcast * mask

    X_ext = np.concatenate([X, ctx_broadcast], axis=2)
    return X_ext, ctx_columns


def make_node_visibility(
    indices: dict[str, dict],
    feature_columns: list[str],
    K: int,                          # number of pairs => N = 2K, nodes 0..K-1 are TW, K..2K-1 are ADR
) -> np.ndarray:
    """Return (N, F_ctx) boolean: True iff node n is allowed to see context feature f.

    Rule:
        indices[<name>]["market"] == "tw"  -> visible to TW nodes (0..K-1) only
        indices[<name>]["market"] == "us"  -> visible to ADR nodes (K..2K-1) only
        indices[<name>]["market"] == "both" or missing -> visible to all (legacy broadcast)
    """
    N = 2 * K
    F_ctx = len(indices) * len(feature_columns)
    vis = np.zeros((N, F_ctx), dtype=bool)
    f_idx = 0
    for idx_name, cfg in indices.items():
        market = cfg.get("market", "both")
        for _ in feature_columns:
            if market == "tw":
                vis[:K, f_idx] = True
            elif market == "us":
                vis[K:, f_idx] = True
            else:
                vis[:, f_idx] = True
            f_idx += 1
    return vis
