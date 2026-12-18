import numpy as np
import pandas as pd
import pytest

from rsps.indicators import INDICATORS, all_votes, trend_score


def make_ohlc(close: np.ndarray, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=len(close))
    c = pd.Series(close, index=idx)
    o = c.shift(1).fillna(c.iloc[0])
    spread = c * 0.005 * (1 + rng.random(len(c)))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) + spread, "Low": np.minimum(o, c) - spread, "Close": c})


def trend(n=600, drift=0.002, vol=0.004, seed=1):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(drift + vol * rng.standard_normal(n)))


@pytest.mark.parametrize("name", list(INDICATORS))
def test_uptrend_votes_up(name):
    need = 0.70 if name == "Parabolic SAR" else 0.9  # SAR is a fast stop by design
    v = INDICATORS[name](make_ohlc(trend(drift=0.002)))
    tail = v.iloc[-100:]
    assert tail.notna().all()
    assert (tail == 1).mean() > need, f"{name} not bullish in a clean uptrend"


@pytest.mark.parametrize("name", list(INDICATORS))
def test_downtrend_votes_down(name):
    need = 0.70 if name == "Parabolic SAR" else 0.9
    v = INDICATORS[name](make_ohlc(trend(drift=-0.002)))
    assert (v.iloc[-100:] == -1).mean() > need, f"{name} not bearish in a clean downtrend"


@pytest.mark.parametrize("name", list(INDICATORS))
def test_no_lookahead(name):
    """The vote at bar t must not change when bars after t are removed."""
    df = make_ohlc(trend(n=700, drift=0.0003, vol=0.02, seed=3))
    full = INDICATORS[name](df)
    cut = 500
    part = INDICATORS[name](df.iloc[:cut])
    pd.testing.assert_series_equal(full.iloc[:cut], part, check_names=False)


@pytest.mark.parametrize("name", list(INDICATORS))
def test_votes_in_range(name):
    v = INDICATORS[name](make_ohlc(trend(n=700, drift=0.0, vol=0.02, seed=5))).dropna()
    assert set(np.unique(v)).issubset({-1.0, 0.0, 1.0})


def test_trend_score_bounds_and_warmup():
    df = make_ohlc(trend(n=700, drift=0.0, vol=0.02, seed=7))
    s = trend_score(all_votes(df))
    assert s.iloc[:60].isna().all()          # most indicators still warming up
    assert s.dropna().between(-1, 1).all()


def test_flip_detected_after_reversal():
    up = trend(n=400, drift=0.002, seed=2)
    down = up[-1] * np.exp(np.cumsum(-0.003 + 0.004 * np.random.default_rng(9).standard_normal(250)))
    s = trend_score(all_votes(make_ohlc(np.concatenate([up, down]))))
    assert s.iloc[399] > 0.8
    assert s.iloc[-1] < -0.5
