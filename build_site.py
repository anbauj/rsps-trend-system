"""Write docs/data.json for the dashboard from the stage-1 and stage-2 outputs.

Daily pipeline:  python run_stage1.py && python run_stage2.py --rebuild && python build_site.py
"""
from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rsps import pipeline as P  # noqa: E402
from rsps.scoring import _close_votes  # noqa: E402
from rsps.universe import UNIVERSE  # noqa: E402


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 5)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def main():
    s1 = json.loads((ROOT / "results" / "stage1.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "results" / "stage2.json").read_text(encoding="utf-8"))
    ser = pd.read_pickle(ROOT / "data" / "_stage2_series.pkl")
    inp = pickle.loads((ROOT / "data" / "_inputs.pkl").read_bytes())
    cash = inp.cash_ret

    main_r, main_w, _ = ser["results"]["RSPS (main)"]
    trad_r = ser["results"]["Traditional only (no crypto)"][0]
    B = ser["bench"]
    lines = {"RSPS (main)": main_r, "Traditional only (no crypto)": trad_r,
             "Equal-weight all 20": B["Equal-weight all 20 (monthly)"], "60/40": B["60/40 S&P 500 / Treasuries"],
             "S&P 500": B["S&P 500 buy & hold"], "Bitcoin": B["Bitcoin buy & hold"]}
    wk = main_r.index[main_r.index.day_of_week == 4]
    curves, dds = {}, {}
    for k, r in lines.items():
        c = (1 + r.fillna(0)).cumprod()
        if k == "Bitcoin":
            c = (1 + r.dropna()).cumprod()
        c = c.reindex(wk)
        curves[k] = c.tolist()
        dds[k] = (c / c.cummax() - 1).tolist()

    yearly = {}
    for k in ["RSPS (main)", "Traditional only (no crypto)", "Equal-weight all 20", "S&P 500"]:
        r = lines[k].dropna()
        yearly[k] = ((1 + r).groupby(r.index.year).prod() - 1).to_dict()

    ex21 = {}
    for k in ["RSPS (main)", "Equal-weight all 20", "S&P 500", "Bitcoin"]:
        r = lines[k].dropna()
        r = r[(r.index >= P.SPLIT) & (r.index.year != 2021)]
        ex21[k] = P.perf(r, cash)

    # current state per asset
    t = inp.closes.index[-1]
    sc = inp.scores["family"].iloc[-1]
    assets = []
    for a in UNIVERSE:
        s = a.symbol
        assets.append({"symbol": s, "market": a.market, "score": sc[s], "rs": inp.rs[s].iloc[-1],
                       "schedule": "daily" if inp.daily_class[s].iloc[-1] else "weekly",
                       "vol": inp.vol63[s].iloc[-1], "weight": float(main_w[s].iloc[-1]),
                       "votes": s1["current_votes"].get(s, {})})

    # head-to-head matrix today
    syms = [a.symbol for a in UNIVERSE]
    M = []
    for x in syms:
        row = []
        for y in syms:
            if x == y:
                row.append(None)
                continue
            r = (inp.closes[x] / inp.closes[y]).dropna()
            row.append(None if len(r) < 130 else float(_close_votes(r).mean(axis=1).iloc[-1]))
        M.append(row)

    wm = main_w.resample("ME").mean()
    groups = {"Crypto": [a.symbol for a in UNIVERSE if a.market == "crypto"],
              "Indices & gold": [a.symbol for a in UNIVERSE if a.market == "index"],
              "Stocks": [a.symbol for a in UNIVERSE if a.market == "stock"]}
    alloc = {k: wm[v].sum(axis=1).tolist() for k, v in groups.items()}

    out = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "as_of": str(t.date()),
        "regime": {"BTC": float(inp.scores["family"]["BTC"].iloc[-1]), "SPX": float(inp.scores["family"]["SPX"].iloc[-1])},
        "assets": assets,
        "indicator_names": list(next(iter(s1["current_votes"].values())).keys()),
        "h2h": {"syms": syms, "z": M},
        "weeks": [str(d.date()) for d in wk],
        "curves": curves, "drawdowns": dds,
        "alloc": {"months": [str(d.date()) for d in wm.index], **alloc},
        "yearly": yearly, "ex2021": ex21,
        "tables": s2["tables"], "crash": s2["crash"], "bootstrap": s2["bootstrap"], "dsr": s2["deflated_sharpe"],
        "stage1": {"n_eff": s1["n_effective"], "corr": s1["correlation"], "spread_post": s1["spread_post"],
                   "spread_pre": s1["spread_pre"], "flips": s1["flips_per_year_median"]},
        "split": str(P.SPLIT.date()),
    }
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "data.json").write_text(json.dumps(clean(out), separators=(",", ":")), encoding="utf-8")
    print("wrote docs/data.json", (ROOT / "docs" / "data.json").stat().st_size // 1024, "KB; as of", out["as_of"])


if __name__ == "__main__":
    main()
