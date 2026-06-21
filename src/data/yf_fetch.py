"""Fetch OHLCV from yfinance, returning a DataFrame with [Open, High, Low, Close, Volume]
indexed by Date.

Symbol convention:
    TW tickers use .TW suffix on TWSE (e.g., '2330.TW').
    ADR tickers use bare US symbol (e.g., 'TSM').
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)


def yf_symbol(market: str, ticker: str) -> str:
    if market == "tw":
        return f"{ticker}.TW"
    return ticker


def fetch_ohlcv(symbol: str, start: str, end: str, max_retry: int = 3) -> pd.DataFrame:
    """Download daily OHLCV for `symbol` from yfinance between `start` and `end` (inclusive).

    `auto_adjust=True` returns dividend/split-adjusted Open/High/Low/Close.
    Returns a DataFrame with columns ['Open','High','Low','Close','Volume'] indexed by Date.
    """
    last_err: Exception | None = None
    for attempt in range(max_retry):
        try:
            df = yf.download(
                symbol,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if df is None or len(df) == 0:
                raise RuntimeError(f"empty download for {symbol}")
            # Flatten potential multi-index columns
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = pd.to_datetime(df.index).normalize()
            df.index.name = "Date"
            return df.astype("float64")
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"yfinance fetch failed for {symbol}: {last_err}")


def read_existing_ohlcv(features_csv: Path) -> pd.DataFrame:
    """Read the OHLCV portion of an existing Multiplex features CSV."""
    df = pd.read_csv(features_csv, parse_dates=["Date"]).set_index("Date").sort_index()
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if not cols:
        raise ValueError(f"{features_csv} has no OHLCV columns")
    return df[cols].astype("float64")


def merge_ohlcv(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Concatenate `old` (e.g., yfinance extension) with `new` (existing project data),
    preferring `new` rows where dates overlap so we don't perturb the existing segment."""
    overlap = old.index.intersection(new.index)
    if len(overlap):
        old = old.drop(overlap)
    combined = pd.concat([old, new]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined
