"""Load per-ticker feature CSVs from the external Multiplex project."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.io import Pair


def _read_ticker(features_dir: Path, ticker: str, columns: list[str]) -> pd.DataFrame:
    csv = features_dir / f"{ticker}.csv"
    df = pd.read_csv(csv, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()

    needed = list(columns) + ["is_long_gap"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{csv} missing columns: {missing}")

    df = df[df["is_long_gap"] != True]  # noqa: E712
    return df[columns].astype("float32")


def load_market(
    features_root: Path,
    market: str,
    tickers: list[str],
    columns: list[str],
) -> dict[str, pd.DataFrame]:
    """market: 'tw' or 'adr'. Returns {ticker: DataFrame indexed by Date}.

    `features_root` should point to the directory containing `{market}/{ticker}.csv`.
    """
    features_dir = features_root / market
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        out[t] = _read_ticker(features_dir, t, columns)
    return out


def load_all(
    features_root: Path,
    pairs: list[Pair],
    columns: list[str],
):
    """Load TW + ADR feature DataFrames from `features_root` (= dir holding `{tw,adr}/*.csv`)."""
    tw = load_market(features_root, "tw", [p.tw for p in pairs], columns)
    adr = load_market(features_root, "adr", [p.adr for p in pairs], columns)
    return tw, adr


def resolve_features_root(cfg_paths: dict, project_root_resolver, external_root: Path) -> Path:
    """v3: pick features dir.
    If `use_extended` is True and `extended_features_dir` exists, use it.
    Otherwise fall back to Multiplex's `features/` subdir.
    """
    if cfg_paths.get("use_extended"):
        ext_dir = project_root_resolver(cfg_paths["extended_features_dir"])
        if ext_dir.exists():
            return ext_dir
    return external_root / "features"
