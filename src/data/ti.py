"""Compute the technical-indicator schema matching the existing features/ CSVs.

Output columns (must match those expected by `loader.py`):
    log_return, log_volume, log_return_z, log_volume_z,
    RSI_14, MACD, MACD_signal, MACD_hist, BB_pos, MA5_dev, MA20_dev
    is_long_gap (always False; v3 doesn't track imputation)

Conventions:
    - log_return  = log(Close/Close.shift(1))
    - log_volume  = log(Volume + 1)
    - *_z         = 60-day rolling z-score (matches Multiplex first-non-NaN at row ~60)
    - RSI_14      = Wilder smoothing of avg up / avg down over 14 days
    - MACD line   = EMA12(Close) - EMA26(Close); signal = EMA9(MACD); hist = MACD - signal
    - BB_pos      = (Close - SMA20) / (2 * STD20)
    - MA5_dev     = (Close - SMA5) / SMA5
    - MA20_dev    = (Close - SMA20) / SMA20
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi


def _macd(close: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    return macd, signal, hist


def _bbpos(close: pd.Series, window: int = 20) -> pd.Series:
    """Bollinger position normalized to ~[0,1]:
        (close - (SMA - 2*STD)) / (4*STD)
    Matches Multiplex's existing features schema."""
    sma = close.rolling(window).mean()
    std = close.rolling(window).std()
    lower = sma - 2.0 * std
    return (close - lower) / (4.0 * std)


def _zscore(s: pd.Series, window: int = 60) -> pd.Series:
    m = s.rolling(window).mean()
    sd = s.rolling(window).std()
    return (s - m) / sd


def compute_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """ohlcv columns: Open, High, Low, Close, Volume.
    Returns a DataFrame with the schema documented above (Date index, float32)."""
    df = ohlcv.copy()
    close = df["Close"].astype("float64")
    volume = df["Volume"].astype("float64").clip(lower=0.0)

    df["log_return"] = np.log(close / close.shift(1))
    df["log_volume"] = np.log(volume + 1.0)
    df["log_return_z"] = _zscore(df["log_return"], window=60)
    df["log_volume_z"] = _zscore(df["log_volume"], window=60)

    df["RSI_14"] = _rsi(close, period=14)
    macd, sig, hist = _macd(close)
    df["MACD"] = macd
    df["MACD_signal"] = sig
    df["MACD_hist"] = hist
    df["BB_pos"] = _bbpos(close, window=20)

    sma5 = close.rolling(5).mean()
    sma20 = close.rolling(20).mean()
    df["MA5_dev"] = (close - sma5) / sma5
    df["MA20_dev"] = (close - sma20) / sma20

    df["is_long_gap"] = False
    # Cast numeric columns to float32 to match existing schema
    num_cols = [c for c in df.columns if c != "is_long_gap"]
    df[num_cols] = df[num_cols].astype("float32")
    return df
