"""Fetch pre-2019 OHLCV for the 14 tickers, concat with existing 2019+ OHLCV,
recompute TIs over the full range, write to data/extended_features/{tw,adr}/<ticker>.csv.

Usage:
    python scripts/08_extend_history.py --config configs/base.yaml --start 2013-01-01
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.ti import compute_features
from src.data.yf_fetch import fetch_ohlcv, merge_ohlcv, read_existing_ohlcv, yf_symbol
from src.utils.io import ensure_dir, load_pairs, load_yaml, resolve


def _fetch_one(market: str, ticker: str, external_root: Path, fetch_start: str, fetch_end: str) -> tuple[pd.DataFrame, dict]:
    sym = yf_symbol(market, ticker)
    fetched = fetch_ohlcv(sym, start=fetch_start, end=fetch_end)
    existing_csv = external_root / "features" / market / f"{ticker}.csv"
    existing = read_existing_ohlcv(existing_csv)
    merged = merge_ohlcv(fetched, existing)
    stats = {
        "ticker": ticker,
        "market": market,
        "yfinance_symbol": sym,
        "fetched_rows": int(len(fetched)),
        "fetched_first": str(fetched.index.min().date()),
        "fetched_last": str(fetched.index.max().date()),
        "existing_rows": int(len(existing)),
        "existing_first": str(existing.index.min().date()),
        "existing_last": str(existing.index.max().date()),
        "merged_rows": int(len(merged)),
        "merged_first": str(merged.index.min().date()),
        "merged_last": str(merged.index.max().date()),
    }
    return merged, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--start", default="2013-01-01", help="yfinance fetch start (inclusive)")
    ap.add_argument("--end", default=None, help="yfinance fetch end (defaults to existing data first date)")
    ap.add_argument("--out-dir", default="data/extended_features")
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    external_root = Path(cfg["paths"]["external_data_root"])
    pairs = load_pairs(cfg["tickers_config"])
    out_dir = ensure_dir(resolve(args.out_dir))
    (out_dir / "tw").mkdir(exist_ok=True)
    (out_dir / "adr").mkdir(exist_ok=True)

    fetch_end = args.end or "2019-01-15"   # small buffer past existing first date
    all_stats: list[dict] = []
    for p in pairs:
        for market, ticker in [("tw", p.tw), ("adr", p.adr)]:
            print(f"\n[{market.upper()}] {ticker}")
            merged, stats = _fetch_one(market, ticker, external_root, args.start, fetch_end)
            feats = compute_features(merged)
            out_csv = out_dir / market / f"{ticker}.csv"
            feats.to_csv(out_csv)
            stats["out_csv"] = str(out_csv)
            stats["final_rows"] = int(len(feats))
            print(f"  fetched {stats['fetched_rows']:5d} ({stats['fetched_first']}..{stats['fetched_last']})  "
                  f"existing {stats['existing_rows']:5d} ({stats['existing_first']}..{stats['existing_last']})  "
                  f"merged {stats['merged_rows']:5d}")
            all_stats.append(stats)

    report = out_dir / "extension_report.json"
    report.write_text(json.dumps(all_stats, indent=2))
    print(f"\nWrote {report}")

    print("\n=== Date-range summary ===")
    print(f"{'Ticker':10s}  {'Market':6s}  {'first':>12s}  {'last':>12s}  {'rows':>6s}")
    for s in all_stats:
        print(f"{s['ticker']:10s}  {s['market']:6s}  {s['merged_first']:>12s}  {s['merged_last']:>12s}  {s['final_rows']:>6d}")


if __name__ == "__main__":
    main()
