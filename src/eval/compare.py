"""Aggregate per-seed runs into a comparison CSV."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def aggregate_runs(runs: list[dict], out_csv: Path,
                   metric_keys: list[str] | None = None) -> pd.DataFrame:
    """runs: list of {model, seed, <metric>: value, ...}. Returns aggregated DataFrame.

    `metric_keys` controls which columns to aggregate (defaults to MAE/MSE/RMSE for back-compat).
    Sort order: ascending for MSE / MAE / RMSE (error metrics), descending for accuracy / F1.
    """
    if metric_keys is None:
        metric_keys = ["MAE", "MSE", "RMSE"]
    df = pd.DataFrame(runs)
    agg_dict = {f"{k}_{stat}": (k, stat) for k in metric_keys for stat in ("mean", "std")}
    agg_dict["n_seeds"] = ("seed", "count")
    agg = df.groupby("model").agg(**agg_dict).reset_index()

    primary = metric_keys[0]
    descending = primary in ("accuracy", "macro_F1")
    sort_col = f"{primary}_mean"
    agg = agg.sort_values(sort_col, ascending=not descending).reset_index(drop=True)
    agg.to_csv(out_csv, index=False)
    return agg
