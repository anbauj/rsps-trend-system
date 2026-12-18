"""Prepare master-calendar inputs, benchmarks and performance statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .analysis import bars_per_year, drop_partial_today, vol_class
from .data import DATA_DIR, _download
from .indicators import all_votes
from .engine import Inputs
from .scoring import rs_tournament, score
from .universe import BY_SYMBOL

SPLIT = pd.Timestamp("2018-01-01")
START = pd.Timestamp("2011-01-01")   # first year is indicator warm-up


def load_extra(ticker: str, name: str) -> pd.Series:
    path = DATA_DIR / f"_{name}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    s = _download(ticker)["Close"].rename(name)
    s.to_csv(path)
    return s


def prepare(prices: dict[str, pd.DataFrame]) -> Inputs:
    prices = {s: drop_partial_today(df) for s, df in prices.items()}
    idx = sorted(set().union(*[df.index for df in prices.values()]))
    idx = pd.DatetimeIndex(idx)
    idx = idx[idx >= START]
    closes = pd.DataFrame({s: df["Close"] for s, df in prices.items()}).reindex(idx.union(
        pd.DatetimeIndex(sorted(set().union(*[df.index for df in prices.values()]))))).ffill().reindex(idx)
    # NaN before each asset's first real bar
    for s, df in prices.items():
        closes.loc[closes.index < df.index[0], s] = np.nan
    rets = closes.pct_change(fill_method=None)

    irx = load_extra("^IRX", "IRX").reindex(idx, method="ffill").fillna(0.0) / 100.0
    gap = pd.Series(idx.to_series().diff().dt.days.fillna(1).values, idx)
    cash_ret = (1 + irx) ** (gap / 365.0) - 1

    votes = {s: all_votes(df) for s, df in prices.items()}
    scores = {}
    for m in ["family", "equal12", "three", "sma200"]:
        scores[m] = pd.DataFrame({s: score(v, m) for s, v in votes.items()}).reindex(idx, method="ffill")
        for s, df in prices.items():
            scores[m].loc[scores[m].index < df.index[0], s] = np.nan

    dcls, vol63 = {}, {}
    for s, df in prices.items():
        c, _ = vol_class(df, s)
        dcls[s] = (c == "daily").reindex(idx, method="ffill").fillna(False).astype(bool)
        n = bars_per_year(s)
        vol63[s] = (np.log(df["Close"]).diff().rolling(63).std() * np.sqrt(n)).reindex(idx, method="ffill")
    rs = rs_tournament(closes)
    return Inputs(closes, rets, cash_ret, scores, pd.DataFrame(dcls), pd.DataFrame(vol63), rs)


# ---------------------------------------------------------------- benchmarks

def rebalanced(rets: pd.DataFrame, weights: dict[str, float] | None, cash_ret: pd.Series, cost_bps: float = 5.0) -> pd.Series:
    """Monthly-rebalanced portfolio; weights=None means equal weight over available assets."""
    idx = rets.index
    R = rets.fillna(0.0)
    out = np.zeros(len(idx))
    w = pd.Series(0.0, index=rets.columns)
    month = None
    for t, d in enumerate(idx):
        if t > 0:
            pr = float((w * R.iloc[t]).sum())
            out[t] = pr
            g = w * (1 + R.iloc[t])
            w = g / (1 + pr) if (1 + pr) > 0 else g
        if d.month != month:
            avail = [c for c in rets.columns if t > 0 and not np.isnan(rets[c].iloc[t])]
            if not avail:
                continue
            if weights is None:
                tgt = pd.Series(1.0 / len(avail), index=avail).reindex(rets.columns).fillna(0.0)
            else:
                tgt = pd.Series(weights).reindex(rets.columns).fillna(0.0)
            out[t] -= float((tgt - w).abs().sum()) * cost_bps * 1e-4
            w, month = tgt, d.month
    return pd.Series(out, idx)


# ---------------------------------------------------------------- statistics

def years(r: pd.Series) -> float:
    return (r.index[-1] - r.index[0]).days / 365.25


def perf(r: pd.Series, cash: pd.Series, turnover: pd.Series | None = None, weights: pd.DataFrame | None = None) -> dict:
    r = r.dropna()
    y = years(r)
    per_year = len(r) / y
    eq = (1 + r).cumprod()
    ex = r - cash.reindex(r.index).fillna(0)
    dd = eq / eq.cummax() - 1
    down = ex[ex < 0]
    monthly = (1 + r).resample("ME").prod() - 1
    out = {
        "cagr": eq.iloc[-1] ** (1 / y) - 1,
        "vol": r.std() * np.sqrt(per_year),
        "sharpe": ex.mean() / ex.std() * np.sqrt(per_year),
        "sortino": ex.mean() / np.sqrt((down ** 2).sum() / len(ex)) * np.sqrt(per_year),
        "max_dd": dd.min(),
        "calmar": (eq.iloc[-1] ** (1 / y) - 1) / abs(dd.min()),
        "worst_month": monthly.min(),
        "total": eq.iloc[-1] - 1,
    }
    if turnover is not None:
        out["turnover_per_yr"] = turnover.reindex(r.index).sum() / y
    if weights is not None:
        out["invested"] = float(weights.reindex(r.index).sum(axis=1).mean())
    return out


def deflated_sharpe(r: pd.Series, cash: pd.Series, trial_sharpes: list[float]) -> dict:
    """Bailey & Lopez de Prado (2014). Sharpe ratios here are per-period (not annualised)."""
    ex = (r - cash.reindex(r.index).fillna(0)).dropna()
    sr = ex.mean() / ex.std()
    T = len(ex)
    g3, g4 = stats.skew(ex), stats.kurtosis(ex, fisher=False)
    N = max(len(trial_sharpes), 2)
    v = np.var(trial_sharpes, ddof=1)
    em = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return {"sr_period": sr, "sr0_period": sr0, "n_trials": N, "dsr": float(stats.norm.cdf(z))}


def block_bootstrap_sharpe_diff(a: pd.Series, b: pd.Series, cash: pd.Series, reps: int = 2000, block: int = 20, seed: int = 0) -> dict:
    """Stationary-block bootstrap CI for annualised Sharpe(a) - Sharpe(b)."""
    df = pd.concat([a, b], axis=1).dropna()
    c = cash.reindex(df.index).fillna(0).values
    X = df.values - c[:, None]
    n = len(X)
    per_year = n / years(df.iloc[:, 0])
    rng = np.random.default_rng(seed)
    diffs = np.empty(reps)
    for k in range(reps):
        idx = np.empty(n, int)
        i = 0
        while i < n:
            s = rng.integers(n)
            L = min(rng.geometric(1 / block), n - i)
            idx[i:i + L] = (s + np.arange(L)) % n
            i += L
        x = X[idx]
        sh = x.mean(0) / x.std(0) * np.sqrt(per_year)
        diffs[k] = sh[0] - sh[1]
    point = (X.mean(0) / X.std(0) * np.sqrt(per_year))
    return {"diff": float(point[0] - point[1]), "lo": float(np.percentile(diffs, 2.5)),
            "hi": float(np.percentile(diffs, 97.5)), "p_le_0": float((diffs <= 0).mean())}
