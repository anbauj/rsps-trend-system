"""Download daily OHLC from Yahoo Finance, convert to USD, cache to data/."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .universe import UNIVERSE, Asset

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
START = "2010-01-01"


def _download(ticker: str, start: str = START) -> pd.DataFrame:
    import yfinance as yf

    import time

    for attempt in range(4):
        df = yf.download(ticker, start=start, auto_adjust=True, progress=False, threads=False)
        if len(df):
            break
        time.sleep(5 * (attempt + 1))
    if not len(df):
        raise RuntimeError(f"no data downloaded for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])


def load_asset(asset: Asset, refresh: bool = False) -> pd.DataFrame:
    """Daily OHLC in USD on the asset's own calendar (crypto 7 days, others trading days)."""
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{asset.symbol}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    df = _download(asset.ticker)
    if asset.fx:
        fx = _download(asset.fx)["Close"].reindex(df.index).ffill()
        for c in ["Open", "High", "Low", "Close"]:
            df[c] = df[c] / fx
        df = df.dropna(subset=["Close"])
    # basic hygiene: drop non-positive prices and enforce High >= max(Open, Close) etc.
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)].copy()
    df["High"] = df[["Open", "High", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "Low", "Close"]].min(axis=1)
    df.to_csv(path)
    return df


def load_all(refresh: bool = False) -> dict[str, pd.DataFrame]:
    return {a.symbol: load_asset(a, refresh) for a in UNIVERSE}
