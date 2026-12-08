"""
common.py - shared helpers for the volatility model (and the Streamlit app):
downloading and caching prices, the stock pool, and small statistics helpers.

The direction experiment (analog_pooled.py) is self-contained and does not use this file.
"""

import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from universe import POOLS, TOP_100

CACHE_DIR = Path(__file__).with_name("data_cache")

# ======================================================================== STOCK POOL
# The 100 largest S&P 500 companies by default (see universe.py).
UNIVERSE = dict(TOP_100)


def use_pool(name: str):
    """Switch the pool in place: "top100" (default) or "20" (the original 20 stocks)."""
    UNIVERSE.clear()
    UNIVERSE.update(POOLS[name])


def print_pool():
    by_sector = {}
    for t, s in UNIVERSE.items():
        by_sector.setdefault(s, []).append(t)
    print(f"\n  Pool: {len(UNIVERSE)} stocks")
    for s in sorted(by_sector):
        print(f"  {s:<24s} {', '.join(by_sector[s])}")


def normalise_ticker(ticker: str) -> str:
    return ticker.upper().strip().replace(".", "-")      # BRK.B -> BRK-B (Yahoo style)


def eval_step(n_stocks: int) -> int:
    """Evaluate every Nth day so a full-pool check stays around 3,500 predictions."""
    return max(3, round(3 * n_stocks / 20))


# ============================================================================== DATA
def _cache_path(ticker, period):
    return CACHE_DIR / f"{ticker}_{period}_{date.today()}.csv"


def _clean(df):
    df = df.dropna(how="all")
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df[["Open", "High", "Low", "Close", "Volume"]]


def fetch_many(tickers, period, batch_size=25, verbose=True) -> dict:
    """Prices for many tickers: today's cache first, then batched Yahoo requests
    (with short pauses, to avoid rate limits), then one-by-one retries for stragglers."""
    import yfinance as yf
    CACHE_DIR.mkdir(exist_ok=True)
    out, missing = {}, []
    for t in tickers:
        p = _cache_path(t, period)
        if p.exists():
            out[t] = pd.read_csv(p, index_col=0, parse_dates=True)
        else:
            missing.append(t)

    if missing:
        if verbose:
            print(f"  Downloading {len(missing)} ticker(s) from Yahoo (in batches of {batch_size})...")
        for b in range(0, len(missing), batch_size):
            batch = missing[b:b + batch_size]
            try:
                raw = yf.download(batch, period=period, auto_adjust=True, group_by="ticker",
                                  threads=True, progress=False)
                for t in batch:
                    try:
                        df = _clean(raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw)
                        if len(df):
                            out[t] = df
                            df.to_csv(_cache_path(t, period))
                    except Exception:
                        pass
            except Exception:
                pass
            if b + batch_size < len(missing):
                time.sleep(2)

    for t in [t for t in missing if t not in out]:
        for attempt in range(3):
            df = yf.Ticker(t).history(period=period, auto_adjust=True)
            if not df.empty:
                out[t] = _clean(df)
                out[t].to_csv(_cache_path(t, period))
                break
            time.sleep(3 * (attempt + 1))
    return out


def fetch_info(ticker: str) -> dict:
    """Company name and sector (cached). Pool stocks use the sector from universe.py."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{ticker}_info.json"
    if cache.exists():
        return json.loads(cache.read_text())
    try:
        import yfinance as yf
        i = yf.Ticker(ticker).info
        info = {"name": i.get("shortName") or ticker,
                "sector": UNIVERSE.get(ticker) or TOP_100.get(ticker) or i.get("sector") or "Unknown"}
    except Exception:
        info = {"name": ticker, "sector": UNIVERSE.get(ticker) or TOP_100.get(ticker, "Unknown")}
    cache.write_text(json.dumps(info))
    return info


# ======================================================================== STATISTICS
def zscore_expanding(s: pd.Series, min_periods: int) -> pd.Series:
    """z-score using only data up to each day (no look-ahead)."""
    return (s - s.expanding(min_periods).mean()) / s.expanding(min_periods).std()


def wquantile(x, w, q):
    """Weighted percentile (q between 0 and 1)."""
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(cw, q), len(x) - 1)])
