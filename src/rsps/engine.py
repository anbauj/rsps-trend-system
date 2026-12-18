"""Two-speed RSPS portfolio backtest.

Timeline on one master calendar (every calendar day any asset trades):
  close of day t : compute scores, decide target weights
  day t+1        : those weights earn day t+1's return (no look-ahead)

Rules
-----
* Trend state per asset with hysteresis: switches ON when score > +entry, OFF when < -entry.
* Regime gate: crypto needs BTC's trend state ON; US single stocks need SPX's trend ON.
  Indices and gold answer only to their own trend.
* Selection (weekly, Friday close): among assets whose trend is ON and regime allows,
  take the top K by relative-strength score. Weights are inverse 63-day volatility,
  capped at `max_weight`; any remainder is held in cash (T-bill rate).
* Two speeds: assets on the DAILY schedule (annualised vol > 45%, back to weekly < 35%)
  are re-checked every day: if their trend or regime switches off they go to cash, and if
  it switches back on they return to their slot. Weekly assets change only on Fridays.
* Minimum hold of 3 days for daily exits, unless the score collapses below -0.5.
* Costs: one-way cost per asset class on every change in weight.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .universe import BY_SYMBOL

COST_BPS = {"crypto": 10.0, "index": 5.0, "stock": 5.0}
EXTRA_COST_BPS = {"NIFTY": 10.0}   # Indian securities transaction tax on top


@dataclass
class Config:
    name: str = "RSPS (family score)"
    score_method: str = "family"
    top_k: int = 4
    max_weight: float = 0.40
    entry: float = 0.2
    use_regime: bool = True
    use_rs: bool = True              # False: hold ALL trending assets, inverse-vol weighted
    schedule: str = "mixed"          # "mixed" | "weekly" | "daily"
    min_hold: int = 3
    panic: float = -0.5
    universe: tuple[str, ...] | None = None
    cost_mult: float = 1.0


@dataclass
class Inputs:
    """Everything precomputed on the master calendar."""
    closes: pd.DataFrame
    rets: pd.DataFrame
    cash_ret: pd.Series
    scores: dict[str, pd.DataFrame]     # method -> DataFrame(asset scores)
    daily_class: pd.DataFrame           # bool: asset on daily schedule
    vol63: pd.DataFrame
    rs: pd.DataFrame
    rs_by_universe: dict = field(default_factory=dict)


@dataclass
class Result:
    config: Config
    returns: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    costs: pd.Series


def _cap(w: pd.Series, cap: float) -> pd.Series:
    w = w.copy()
    for _ in range(20):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        free = ~over & (w > 0)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w


def run(inp: Inputs, cfg: Config, rs: pd.DataFrame | None = None) -> Result:
    syms = list(cfg.universe or inp.closes.columns)
    idx = inp.closes.index
    sc = inp.scores[cfg.score_method][syms]
    R = inp.rets[syms].fillna(0.0).values
    S = sc.values
    RS = (rs if rs is not None else inp.rs)[syms].values
    V = inp.vol63[syms].values
    if cfg.schedule == "mixed":
        D = inp.daily_class[syms].values
    else:
        D = np.full((len(idx), len(syms)), cfg.schedule == "daily")
    fri = (idx.day_of_week == 4)
    cost = np.array([(COST_BPS[BY_SYMBOL[s].market] + EXTRA_COST_BPS.get(s, 0.0)) * 1e-4 * cfg.cost_mult for s in syms])
    gate = []
    for s in syms:
        m = BY_SYMBOL[s].market
        gate.append("BTC" if m == "crypto" and s != "BTC" else ("SPX" if m == "stock" else None))
    pos = {s: i for i, s in enumerate(syms)}
    full_sc = inp.scores[cfg.score_method]

    n, k = len(idx), len(syms)
    trend_on = np.zeros(k, bool)
    regime_btc = regime_spx = False
    w = np.zeros(k)                  # current (drifted) weights
    slot = np.zeros(k)               # target weight of each asset's slot from last weekly selection
    held_since = np.full(k, -10**9)
    out_r, out_w, out_t, out_c = np.zeros(n), np.zeros((n, k)), np.zeros(n), np.zeros(n)
    btc = full_sc["BTC"].values if "BTC" in full_sc else None
    spx = full_sc["SPX"].values if "SPX" in full_sc else None

    for t in range(n):
        # 1) earn today's return with yesterday's weights
        if t > 0:
            cash_w = max(0.0, 1.0 - w.sum())
            pr = float(w @ R[t]) + cash_w * inp.cash_ret.iloc[t]
            out_r[t] = pr
            gross = w * (1 + R[t])
            tot = gross.sum() + cash_w * (1 + inp.cash_ret.iloc[t])
            w = gross / tot if tot > 0 else w
        # 2) update trend / regime states with hysteresis (state changes only on own schedule)
        s_t = S[t]
        for j in range(k):
            if np.isnan(s_t[j]):
                trend_on[j] = False
                continue
            if not (D[t, j] or fri[t]):
                continue
            if s_t[j] > cfg.entry:
                trend_on[j] = True
            elif s_t[j] < -cfg.entry:
                trend_on[j] = False
        btc_check = fri[t] or (D[t, pos["BTC"]] if "BTC" in pos else cfg.schedule != "weekly")
        if btc is not None and not np.isnan(btc[t]) and btc_check:
            regime_btc = True if btc[t] > cfg.entry else (False if btc[t] < -cfg.entry else regime_btc)
        if spx is not None and not np.isnan(spx[t]) and fri[t]:
            regime_spx = True if spx[t] > cfg.entry else (False if spx[t] < -cfg.entry else regime_spx)

        def allowed(j):
            if not trend_on[j]:
                return False
            if not cfg.use_regime or gate[j] is None:
                return True
            return regime_btc if gate[j] == "BTC" else regime_spx

        new_w = w.copy()
        # 3) weekly selection
        if fri[t]:
            elig = [j for j in range(k) if allowed(j) and not np.isnan(V[t, j]) and V[t, j] > 0]
            if cfg.use_rs:
                elig = [j for j in elig if not np.isnan(RS[t, j])]
                elig = sorted(elig, key=lambda j: -RS[t, j])[: cfg.top_k]
            slot[:] = 0.0
            if elig:
                iv = pd.Series({j: 1.0 / V[t, j] for j in elig})
                tgt = _cap(iv / iv.sum(), cfg.max_weight)
                for j, x in tgt.items():
                    slot[j] = x
            for j in range(k):
                if slot[j] == 0 and w[j] > 0:
                    new_w[j] = 0.0
                elif slot[j] > 0 and (not D[t, j] or allowed(j)):
                    if w[j] == 0:
                        held_since[j] = t
                    new_w[j] = slot[j]
        # 4) daily checks for daily-schedule assets
        for j in range(k):
            if not D[t, j] or slot[j] == 0:
                continue
            if w[j] > 0 and not allowed(j):
                if t - held_since[j] >= cfg.min_hold or (not np.isnan(s_t[j]) and s_t[j] < cfg.panic):
                    new_w[j] = 0.0
            elif w[j] == 0 and new_w[j] == 0 and allowed(j):
                free = max(0.0, 1.0 - new_w.sum())
                new_w[j] = min(slot[j], free)
                if new_w[j] > 0:
                    held_since[j] = t
        dw = np.abs(new_w - w)
        out_t[t] = dw.sum()
        c = float(dw @ cost)
        out_c[t] = c
        out_r[t] -= c          # trading at the close of t costs money on day t
        w = new_w
        out_w[t] = w
    return Result(cfg, pd.Series(out_r, idx), pd.DataFrame(out_w, idx, syms), pd.Series(out_t, idx), pd.Series(out_c, idx))


def run_variant(inp: Inputs, base: Config, **kw) -> Result:
    cfg = replace(base, **kw)
    rs = None
    if cfg.universe is not None:
        key = tuple(cfg.universe)
        if key not in inp.rs_by_universe:
            from .scoring import rs_tournament
            inp.rs_by_universe[key] = rs_tournament(inp.closes[list(key)])
        rs = inp.rs_by_universe[key]
    return run(inp, cfg, rs)
