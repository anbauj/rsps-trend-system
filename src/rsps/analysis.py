"""Stage-1 diagnostics: redundancy, whipsaw, predictive content, volatility classing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import INDICATORS, all_votes, trend_score
from .universe import BY_SYMBOL

SPLIT = "2018-01-01"   # stage 2 uses data before this to design, after it to test


def bars_per_year(symbol: str) -> int:
    return 365 if BY_SYMBOL[symbol].calendar == "24/7" else 252


def drop_partial_today(df: pd.DataFrame) -> pd.DataFrame:
    today = pd.Timestamp.today().normalize()
    return df[df.index < today]


def compute_votes(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {s: all_votes(df) for s, df in prices.items()}


def pooled_correlation(votes: dict[str, pd.DataFrame], step: int = 5) -> pd.DataFrame:
    stacked = pd.concat([v.iloc[::step] for v in votes.values()]).dropna()
    return stacked.corr()


def effective_number(corr: pd.DataFrame) -> float:
    """Participation ratio of the correlation eigenvalues: 12 if independent, 1 if identical."""
    lam = np.linalg.eigvalsh(corr.values)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def flips_per_year(votes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {}
    for s, v in votes.items():
        v = v.dropna(how="all")
        years = len(v) / bars_per_year(s)
        rows[s] = (v.diff().abs() > 0).sum() / years
    return pd.DataFrame(rows).T


def forward_spread(prices, votes, horizon_days: int = 7, period: str = "all") -> pd.DataFrame:
    """Vol-normalised forward return when vote=+1 minus when vote=-1.

    Signal at close t, entry at close t+1 (one bar later), exit one calendar week later.
    Returns are divided by trailing daily vol * sqrt(h) so assets are comparable.
    Non-overlapping samples (one per week) per asset. Result: mean spread and t-stat per
    indicator per market, computed by pooling assets.
    """
    recs = []
    for s, df in prices.items():
        h = 7 if BY_SYMBOL[s].calendar == "24/7" else 5
        c = df["Close"]
        lr = np.log(c)
        fwd = lr.shift(-(1 + h)) - lr.shift(-1)
        vol = lr.diff().rolling(63).std() * np.sqrt(h)
        z = (fwd / vol)
        sel = np.arange(len(c)) % h == 0
        frame = votes[s].copy()
        frame["z"] = z
        frame["score"] = trend_score(votes[s])
        frame = frame[sel].dropna(subset=["z"])
        if period == "pre":
            frame = frame[frame.index < SPLIT]
        elif period == "post":
            frame = frame[frame.index >= SPLIT]
        frame["market"] = BY_SYMBOL[s].market
        frame["asset"] = s
        recs.append(frame)
    allf = pd.concat(recs)
    out = []
    for mkt, g in list(allf.groupby("market")) + [("all", allf)]:
        for name in list(INDICATORS) + ["score"]:
            if name == "score":
                up, dn = g.loc[g["score"] > 0.2, "z"], g.loc[g["score"] < -0.2, "z"]
            else:
                up, dn = g.loc[g[name] == 1, "z"], g.loc[g[name] == -1, "z"]
            if len(up) < 30 or len(dn) < 30:
                continue
            diff = up.mean() - dn.mean()
            se = np.sqrt(up.var() / len(up) + dn.var() / len(dn))
            out.append({"market": mkt, "indicator": name, "spread": diff, "t": diff / se,
                        "n_up": len(up), "n_dn": len(dn)})
    return pd.DataFrame(out), allf


def score_buckets(allf: pd.DataFrame) -> pd.DataFrame:
    bins = [-1.01, -0.6, -0.2, 0.2, 0.6, 1.01]
    labels = ["≤ -0.6", "-0.6 to -0.2", "-0.2 to 0.2", "0.2 to 0.6", "≥ 0.6"]
    f = allf.dropna(subset=["score"]).copy()
    f["bucket"] = pd.cut(f["score"], bins, labels=labels)
    g = f.groupby(["market", "bucket"], observed=True)["z"]
    return pd.DataFrame({"mean_z": g.mean(), "se": g.std() / np.sqrt(g.count()), "n": g.count()}).reset_index()


def vol_class(df: pd.DataFrame, symbol: str, hi: float = 0.45, lo: float = 0.35) -> pd.Series:
    """'daily' / 'weekly' schedule with hysteresis, reviewed at each month end."""
    n = bars_per_year(symbol)
    vol = np.log(df["Close"]).diff().rolling(n, min_periods=n // 2).std() * np.sqrt(n)
    month_end = vol.groupby(vol.index.to_period("M")).tail(1).dropna()
    state, out = None, {}
    for d, v in month_end.items():
        if state is None:
            state = "daily" if v > 0.40 else "weekly"
        elif state == "weekly" and v > hi:
            state = "daily"
        elif state == "daily" and v < lo:
            state = "weekly"
        out[d] = state
    cls = pd.Series(out)
    return cls.reindex(df.index, method="ffill"), vol
