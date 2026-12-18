"""Asset universe: crypto, indices and a frozen 2014 list of top companies.

Survivorship control: the "top companies" are the ten largest US-listed companies by
market capitalisation at the END of 2014 (approximate public rankings), frozen. Using
today's largest companies would select the winners in advance.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Asset:
    symbol: str          # short name used everywhere
    ticker: str          # Yahoo Finance ticker
    market: str          # "crypto" | "index" | "stock"
    fx: str | None = None   # Yahoo FX ticker to convert to USD (units of local currency per USD)
    calendar: str = "trading"  # "trading" (5-day) or "24/7"


UNIVERSE: list[Asset] = [
    # Crypto (24/7 markets)
    Asset("BTC", "BTC-USD", "crypto", calendar="24/7"),
    Asset("ETH", "ETH-USD", "crypto", calendar="24/7"),
    Asset("SOL", "SOL-USD", "crypto", calendar="24/7"),
    Asset("BNB", "BNB-USD", "crypto", calendar="24/7"),
    Asset("XRP", "XRP-USD", "crypto", calendar="24/7"),
    # Indices and gold (tradable ETFs in USD where possible; local indices converted to USD)
    Asset("SPX", "SPY", "index"),
    Asset("NDX", "QQQ", "index"),
    Asset("NIFTY", "^NSEI", "index", fx="INR=X"),
    Asset("NIKKEI", "^N225", "index", fx="JPY=X"),
    Asset("GOLD", "GLD", "index"),
    # Top 10 US companies by market cap, end-2014 (frozen)
    Asset("AAPL", "AAPL", "stock"),
    Asset("XOM", "XOM", "stock"),
    Asset("MSFT", "MSFT", "stock"),
    Asset("BRK", "BRK-B", "stock"),
    Asset("GOOGL", "GOOGL", "stock"),
    Asset("JNJ", "JNJ", "stock"),
    Asset("WFC", "WFC", "stock"),
    Asset("GE", "GE", "stock"),
    Asset("WMT", "WMT", "stock"),
    Asset("JPM", "JPM", "stock"),
]

BY_SYMBOL = {a.symbol: a for a in UNIVERSE}
