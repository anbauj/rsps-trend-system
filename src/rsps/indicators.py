"""Twelve trend-following indicators, each turned into a vote in {-1, 0, +1}.

Conventions
-----------
* Input: daily OHLC DataFrame on the asset's own calendar (columns Open/High/Low/Close).
* Every vote at bar t uses data up to and including the close of bar t only (no look-ahead).
  The backtest (stage 2) trades on the NEXT bar.
* Votes are NaN during the warm-up period, when the indicator is not yet defined.
* Parameters are standard textbook defaults and are deliberately NOT optimised.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- helpers

def _sign(x: pd.Series) -> pd.Series:
    out = np.sign(x)
    return out.where(x.notna())


def _wilder(x: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing (RMA), as used by ATR / ADX."""
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return _wilder(tr, n)


# ---------------------------------------------------------------- the 12 indicators

def v_price_sma200(df):
    """1. Close above its 200-day simple moving average."""
    sma = df["Close"].rolling(200).mean()
    return _sign(df["Close"] - sma)


def v_golden_cross(df):
    """2. 50-day SMA above 200-day SMA."""
    return _sign(df["Close"].rolling(50).mean() - df["Close"].rolling(200).mean())


def v_ema_cross(df):
    """3. 21-day EMA above 55-day EMA."""
    c = df["Close"]
    e1 = c.ewm(span=21, adjust=False, min_periods=21).mean()
    e2 = c.ewm(span=55, adjust=False, min_periods=55).mean()
    return _sign(e1 - e2)


def v_macd(df):
    """4. MACD(12, 26) line above zero (fast EMA above slow EMA).

    The popular "MACD above its signal line" rule measures ACCELERATION, not direction:
    in a steady trend it flips at random (our tests show this), so the zero-line form
    is used for a trend vote."""
    c = df["Close"]
    line = c.ewm(span=12, adjust=False, min_periods=26).mean() - c.ewm(span=26, adjust=False, min_periods=26).mean()
    return _sign(line)


def v_supertrend(df, n: int = 10, mult: float = 3.0):
    """5. Supertrend(10, 3): ATR trailing band that flips with the trend."""
    h, l, c = df["High"].values, df["Low"].values, df["Close"].values
    a = atr(df, n).values
    mid = (h + l) / 2
    up_b, lo_b = mid + mult * a, mid - mult * a
    out = np.full(len(c), np.nan)
    fu, fl, d = np.nan, np.nan, 1
    for i in range(len(c)):
        if np.isnan(a[i]):
            continue
        if np.isnan(fu):
            fu, fl = up_b[i], lo_b[i]
            d = 1 if c[i] >= mid[i] else -1
        else:
            fu = up_b[i] if (up_b[i] < fu or c[i - 1] > fu) else fu
            fl = lo_b[i] if (lo_b[i] > fl or c[i - 1] < fl) else fl
            if d == 1 and c[i] < fl:
                d = -1
            elif d == -1 and c[i] > fu:
                d = 1
        out[i] = d
    return pd.Series(out, index=df.index)


def v_dmi_adx(df, n: int = 14, threshold: float = 20.0):
    """6. DMI direction (+DI vs -DI), only when ADX > 20 shows a real trend; else 0."""
    h, l = df["High"], df["Low"]
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi, ndi = 100 * _wilder(pdm, n) / a, 100 * _wilder(ndm, n) / a
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi)
    adx = _wilder(dx, n)
    vote = _sign(pdi - ndi).where(adx > threshold, 0.0)
    return vote.where(adx.notna())


def v_aroon(df, n: int = 25):
    """7. Aroon(25): the recent high is more recent than the recent low."""
    w = n + 1
    since_hi = df["High"].rolling(w).apply(lambda x: n - np.argmax(x), raw=True)
    since_lo = df["Low"].rolling(w).apply(lambda x: n - np.argmin(x), raw=True)
    return _sign(since_lo - since_hi)


def v_donchian(df, n: int = 20):
    """8. Donchian(20) breakout: +1 after a close above the prior 20-day high,
    -1 after a close below the prior 20-day low; holds its state in between."""
    hi = df["High"].rolling(n).max().shift(1)
    lo = df["Low"].rolling(n).min().shift(1)
    ev = pd.Series(np.where(df["Close"] > hi, 1.0, np.where(df["Close"] < lo, -1.0, np.nan)), index=df.index)
    st = ev.ffill()
    return st.where(hi.notna())


def v_ichimoku(df):
    """9. Ichimoku(9, 26, 52): +1 above the cloud, -1 below, 0 inside.
    The cloud plotted at t was computed from data at t-26, so no look-ahead."""
    h, l = df["High"], df["Low"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    top, bot = np.maximum(span_a, span_b), np.minimum(span_a, span_b)
    c = df["Close"]
    out = pd.Series(np.where(c > top, 1.0, np.where(c < bot, -1.0, 0.0)), index=df.index)
    return out.where(span_b.notna())


def v_psar(df, step: float = 0.02, max_af: float = 0.2):
    """10. Parabolic SAR(0.02, 0.2): +1 while price is above the SAR."""
    h, l = df["High"].values, df["Low"].values
    n = len(h)
    out = np.full(n, np.nan)
    if n < 3:
        return pd.Series(out, index=df.index)
    up = h[1] > h[0]
    sar = l[0] if up else h[0]
    ep = h[1] if up else l[1]
    af = step
    for i in range(2, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, max_af)
        else:
            sar = max(sar, h[i - 1], h[i - 2])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, max_af)
        out[i] = 1.0 if up else -1.0
    out[:20] = np.nan  # let the recursion settle
    return pd.Series(out, index=df.index)


def v_tsmom(df, lookback: int = 252, skip: int = 21):
    """11. Time-series momentum: return from t-252 to t-21 (12 months skipping the last 1)."""
    c = df["Close"]
    return _sign(c.shift(skip) / c.shift(lookback) - 1.0)


def v_regression_slope(df, n: int = 63):
    """12. Sign of the OLS slope of log price over the last 63 bars (about one quarter)."""
    y = np.log(df["Close"])
    x = np.arange(n) - (n - 1) / 2
    w = x / (x ** 2).sum()
    slope = y.rolling(n).apply(lambda v: float(np.dot(w, v)), raw=True)
    return _sign(slope)


INDICATORS = {
    "Price > SMA200": v_price_sma200,
    "SMA50 > SMA200": v_golden_cross,
    "EMA21 > EMA55": v_ema_cross,
    "MACD": v_macd,
    "Supertrend": v_supertrend,
    "DMI/ADX": v_dmi_adx,
    "Aroon": v_aroon,
    "Donchian 20": v_donchian,
    "Ichimoku": v_ichimoku,
    "Parabolic SAR": v_psar,
    "TS momentum 12-1": v_tsmom,
    "Regression slope": v_regression_slope,
}


def all_votes(df: pd.DataFrame) -> pd.DataFrame:
    """DataFrame of the 12 votes (columns) for one asset."""
    return pd.DataFrame({k: f(df) for k, f in INDICATORS.items()})


def trend_score(votes: pd.DataFrame, min_valid: int = 9) -> pd.Series:
    """Average vote in [-1, 1]; NaN until at least `min_valid` indicators are defined."""
    s = votes.mean(axis=1, skipna=True)
    return s.where(votes.notna().sum(axis=1) >= min_valid)
