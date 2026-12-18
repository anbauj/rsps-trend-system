import numpy as np
import pandas as pd

from rsps.engine import Config, Inputs, run

SYMS = ["BTC", "ETH", "SPX", "GOLD", "AAPL"]


def make_inputs(n=300, seed=0, score_val=0.8):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    rets = pd.DataFrame(rng.normal(0.0005, 0.02, (n, len(SYMS))), idx, SYMS)
    closes = (1 + rets).cumprod() * 100
    sc = pd.DataFrame(score_val, idx, SYMS)
    scores = {m: sc for m in ["family", "equal12", "three", "sma200"]}
    rs = pd.DataFrame(np.tile(np.linspace(0.9, 0.1, len(SYMS)), (n, 1)), idx, SYMS)
    vol = pd.DataFrame(0.3, idx, SYMS)
    daily = pd.DataFrame(False, idx, SYMS)
    daily[["BTC", "ETH"]] = True
    return Inputs(closes, rets, pd.Series(0.0001, idx), scores, daily, vol, rs)


def test_no_lookahead():
    """Changing returns after day T must not change any weight decided up to day T."""
    a = make_inputs()
    b = make_inputs()
    b.rets.iloc[200:] = -b.rets.iloc[200:] * 3
    ra, rb = run(a, Config()), run(b, Config())
    pd.testing.assert_frame_equal(ra.weights.iloc[:200], rb.weights.iloc[:200])
    pd.testing.assert_series_equal(ra.returns.iloc[:200], rb.returns.iloc[:200])


def test_all_down_means_cash():
    r = run(make_inputs(score_val=-0.8), Config())
    assert r.weights.abs().sum().sum() == 0
    assert np.allclose(r.returns.iloc[1:], 0.0001)


def test_top_k_and_cap():
    r = run(make_inputs(), Config(top_k=2, max_weight=0.4))
    fridays = r.weights[r.weights.index.day_of_week == 4]
    w = fridays.iloc[-1]          # caps apply at rebalance; weights drift in between
    assert (w > 0).sum() <= 2
    assert w.max() <= 0.4 + 1e-9
    # highest RS assets are selected
    assert set(w[w > 0].index) <= {"BTC", "ETH"}


def test_regime_gate_blocks_crypto_and_stocks():
    inp = make_inputs()
    for m in inp.scores:
        inp.scores[m] = inp.scores[m].copy()
        inp.scores[m][["BTC", "SPX"]] = -0.8   # both regimes off
    r = run(inp, Config())
    held = r.weights.sum()
    assert held["ETH"] == 0 and held["AAPL"] == 0 and held["BTC"] == 0 and held["SPX"] == 0
    assert held["GOLD"] > 0                       # gold answers only to its own trend


def test_costs_reduce_returns():
    a = run(make_inputs(), Config(cost_mult=0.0))
    b = run(make_inputs(), Config(cost_mult=5.0))
    assert b.returns.sum() < a.returns.sum()
    assert a.turnover.sum() > 0
