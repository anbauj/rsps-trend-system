"""Turn the 12 votes into a trend score, and build the relative-strength tournament.

Indicator families were found by hierarchical clustering of the vote correlations using
DESIGN-PERIOD data only (before 2018), then fixed:
  * medium-term: EMA cross, MACD, Supertrend, DMI/ADX, Aroon, Donchian, Ichimoku,
    regression slope (+ Parabolic SAR, which clusters alone only because it is noisy)
  * long-term: price > SMA200, SMA50 > SMA200, 12-1 month time-series momentum
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MEDIUM = ["EMA21 > EMA55", "MACD", "Supertrend", "DMI/ADX", "Aroon", "Donchian 20",
          "Ichimoku", "Regression slope", "Parabolic SAR"]
LONG = ["Price > SMA200", "SMA50 > SMA200", "TS momentum 12-1"]
THREE = ["EMA21 > EMA55", "Price > SMA200", "TS momentum 12-1"]


def score(votes: pd.DataFrame, method: str = "family") -> pd.Series:
    """Trend score in [-1, 1]."""
    if method == "family":
        m, l = votes[MEDIUM], votes[LONG]
        s = 0.5 * m.mean(axis=1) + 0.5 * l.mean(axis=1)
        ok = (m.notna().sum(axis=1) >= 7) & (l.notna().sum(axis=1) >= 2)
    elif method == "equal12":
        s = votes.mean(axis=1)
        ok = votes.notna().sum(axis=1) >= 9
    elif method == "three":
        s = votes[THREE].mean(axis=1)
        ok = votes[THREE].notna().sum(axis=1) >= 2
    elif method == "sma200":
        s = votes["Price > SMA200"]
        ok = s.notna()
    else:
        raise ValueError(method)
    return s.where(ok)


# ---------------------------------------------------------------- relative strength

def _close_votes(c: pd.Series) -> pd.DataFrame:
    """Close-only trend votes for a price RATIO (ratios have no meaningful high/low)."""
    e1 = c.ewm(span=21, adjust=False, min_periods=21).mean()
    e2 = c.ewm(span=55, adjust=False, min_periods=55).mean()
    macd = c.ewm(span=12, adjust=False, min_periods=26).mean() - c.ewm(span=26, adjust=False, min_periods=26).mean()
    y = np.log(c)
    n = 63
    t = pd.Series(np.arange(len(c), dtype=float), index=c.index)
    cov = (t * y).rolling(n).mean() - t.rolling(n).mean() * y.rolling(n).mean()
    var = (n * n - 1) / 12.0
    slope = cov / var
    mom = c.shift(21) / c.shift(126) - 1
    out = pd.DataFrame({"ema": np.sign(e1 - e2), "macd": np.sign(macd), "slope": np.sign(slope), "mom": np.sign(mom)})
    return out.where(pd.DataFrame({"ema": e2, "macd": macd, "slope": slope, "mom": mom}).notna())


def rs_tournament(closes: pd.DataFrame) -> pd.DataFrame:
    """RS score per asset per day = share of head-to-head ratio trends it wins.

    For every pair (A, B) the ratio A/B is scored with four close-only trend votes; A wins
    if the average is > 0. An asset's RS score is the fraction of valid matchups won.
    `closes` must be on one common calendar (forward-filled, NaN before an asset exists).
    """
    syms = list(closes.columns)
    wins = pd.DataFrame(0.0, index=closes.index, columns=syms)
    games = pd.DataFrame(0.0, index=closes.index, columns=syms)
    for i, a in enumerate(syms):
        for b in syms[i + 1:]:
            r = (closes[a] / closes[b]).dropna()
            if len(r) < 130:
                continue
            s = _close_votes(r).mean(axis=1, skipna=False).reindex(closes.index)
            valid = s.notna()
            a_wins = (s > 0).astype(float)
            b_wins = (s < 0).astype(float)
            wins[a] += a_wins.where(valid, 0.0)
            wins[b] += b_wins.where(valid, 0.0)
            games[a] += valid.astype(float)
            games[b] += valid.astype(float)
    return (wins / games).where(games >= 3)
