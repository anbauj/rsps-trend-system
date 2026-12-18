"""Stage 2: backtest the two-speed RSPS, benchmarks, comparison variants, robustness."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rsps import pipeline as P  # noqa: E402
from rsps.data import load_all  # noqa: E402
from rsps.engine import Config, run_variant  # noqa: E402
from rsps.universe import UNIVERSE  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
BLUE, ORANGE, GREEN, GOLD, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9aa4af"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

CRYPTO = tuple(a.symbol for a in UNIVERSE if a.market == "crypto")
TRAD = tuple(a.symbol for a in UNIVERSE if a.market != "crypto")

VARIANTS = {
    # name: overrides of the base Config
    "RSPS (main)": {},
    "Score: equal 12 votes": {"score_method": "equal12"},
    "Score: 3 indicators": {"score_method": "three"},
    "Score: 200-day average only": {"score_method": "sma200"},
    "No regime gate": {"use_regime": False},
    "No RS ranking (all trending)": {"use_rs": False},
    "All weekly": {"schedule": "weekly"},
    "All daily": {"schedule": "daily"},
    "Top 2": {"top_k": 2},
    "Top 6": {"top_k": 6},
    "Entry band 0 (no hysteresis)": {"entry": 0.0},
    "Entry band 0.4": {"entry": 0.4},
    "Costs x3": {"cost_mult": 3.0},
    "Crypto only": {"universe": CRYPTO},
    "Traditional only (no crypto)": {"universe": TRAD},
}

CRASHES = {
    "Crypto 2018 bear (Jan-Dec 2018)": ("2018-01-07", "2018-12-15"),
    "Q4 2018 equity sell-off": ("2018-10-01", "2018-12-24"),
    "COVID crash (Feb-Mar 2020)": ("2020-02-19", "2020-03-23"),
    "2022 bear (Jan-Oct 2022)": ("2022-01-03", "2022-10-12"),
    "Crypto 2022 (Nov 2021-Nov 2022)": ("2021-11-09", "2022-11-21"),
}


def period(r, which):
    if which == "design":
        return r[r.index < P.SPLIT]
    if which == "test":
        return r[r.index >= P.SPLIT]
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    cache = ROOT / "data" / "_inputs.pkl"
    if cache.exists() and "--rebuild" not in sys.argv:
        inp = pickle.loads(cache.read_bytes())
    else:
        print("Preparing inputs (indicators + 190-pair RS tournament)...")
        inp = P.prepare(load_all())
        cache.write_bytes(pickle.dumps(inp))
    cash = inp.cash_ret

    base = Config()
    results = {}
    for name, kw in VARIANTS.items():
        results[name] = run_variant(inp, base, name=name, **kw)
        print(f"  ran {name}")

    # ---- benchmarks
    spy_ief = pd.concat([inp.rets["SPX"], P.load_extra("IEF", "IEF").reindex(inp.closes.index).ffill().pct_change(fill_method=None)], axis=1)
    spy_ief.columns = ["SPX", "IEF"]
    bench = {
        "Equal-weight all 20 (monthly)": P.rebalanced(inp.rets, None, cash),
        "Equal-weight traditional 15": P.rebalanced(inp.rets[list(TRAD)], None, cash),
        "60/40 S&P 500 / Treasuries": P.rebalanced(spy_ief, {"SPX": 0.6, "IEF": 0.4}, cash),
        "S&P 500 buy & hold": inp.rets["SPX"].fillna(0.0),
        "Bitcoin buy & hold": inp.rets["BTC"],
    }

    # ---- tables
    def table(which):
        rows = {}
        for k, r in results.items():
            rows[k] = P.perf(period(r.returns, which), cash, r.turnover, r.weights)
        for k, r in bench.items():
            rr = period(r.dropna(), which)
            if len(rr) > 200:
                rows[k] = P.perf(rr, cash)
        return pd.DataFrame(rows).T

    tabs = {w: table(w) for w in ["full", "design", "test"]}

    # ---- crash windows (total return over each window)
    crash = {}
    show = ["RSPS (main)", "Traditional only (no crypto)", "Crypto only"]
    for cname, (a, b) in CRASHES.items():
        row = {}
        for k in show:
            r = results[k].returns.loc[a:b]
            row[k] = float((1 + r).prod() - 1)
        for k in ["Equal-weight all 20 (monthly)", "Equal-weight traditional 15", "S&P 500 buy & hold", "Bitcoin buy & hold"]:
            r = bench[k].loc[a:b].dropna()
            row[k] = float((1 + r).prod() - 1)
        crash[cname] = row
    crash = pd.DataFrame(crash).T

    # ---- robustness on the TEST period
    test_sr = [P.perf(period(r.returns, "test"), cash)["sharpe"] / np.sqrt(365) for r in results.values()]
    main_r = period(results["RSPS (main)"].returns, "test")
    dsr = P.deflated_sharpe(main_r, cash, test_sr)
    boot = {
        "vs equal-weight all 20": P.block_bootstrap_sharpe_diff(main_r, period(bench["Equal-weight all 20 (monthly)"], "test"), cash),
        "vs 200-day-only score": P.block_bootstrap_sharpe_diff(main_r, period(results["Score: 200-day average only"].returns, "test"), cash),
        "vs equal 12 votes": P.block_bootstrap_sharpe_diff(main_r, period(results["Score: equal 12 votes"].returns, "test"), cash),
        "traditional-only vs EW traditional": P.block_bootstrap_sharpe_diff(
            period(results["Traditional only (no crypto)"].returns, "test"), period(bench["Equal-weight traditional 15"], "test"), cash),
    }

    # ---- figures
    def curve(r):
        r = r.dropna()
        return (1 + r).cumprod()

    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    lines = [("RSPS (main)", results["RSPS (main)"].returns, BLUE, 2.2),
             ("Traditional only (no crypto)", results["Traditional only (no crypto)"].returns, GREEN, 1.4),
             ("Equal-weight all 20", bench["Equal-weight all 20 (monthly)"], ORANGE, 1.2),
             ("60/40", bench["60/40 S&P 500 / Treasuries"], GREY, 1.2),
             ("S&P 500", bench["S&P 500 buy & hold"], "#555", 1.0)]
    for lab, r, c, lw in lines:
        cu = curve(r); axes[0].plot(cu.index, cu.values, c=c, lw=lw, label=lab)
        dd = cu / cu.cummax() - 1; axes[1].plot(dd.index, dd.values * 100, c=c, lw=lw * .7)
    axes[0].set_yscale("log"); axes[0].axvline(P.SPLIT, c="k", ls=":", lw=.8)
    axes[0].text(P.SPLIT, axes[0].get_ylim()[1], "  test period →", va="top", fontsize=8)
    axes[0].set_ylabel("growth of $1 (log)"); axes[0].legend(fontsize=8)
    axes[1].set_ylabel("drawdown %"); axes[0].set_title("Two-speed RSPS vs benchmarks, net of costs (2011 to today)")
    fig.tight_layout(); fig.savefig(FIG / "equity_curves.png", dpi=160); plt.close(fig)

    t = tabs["test"]
    order = list(VARIANTS) + [k for k in bench if k in t.index]
    fig, ax = plt.subplots(figsize=(9, 7))
    for k in order:
        if k not in t.index:
            continue
        c = BLUE if k == "RSPS (main)" else (GREY if k in bench else GOLD)
        ax.scatter(t.loc[k, "max_dd"] * 100, t.loc[k, "sharpe"], c=c, s=40 if k != "RSPS (main)" else 90, zorder=3)
        ax.annotate(k, (t.loc[k, "max_dd"] * 100, t.loc[k, "sharpe"]), fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax.set_xlabel("max drawdown % (test period)"); ax.set_ylabel("Sharpe (test period)")
    ax.set_title("Every variant and benchmark, 2018 onward (blue = main, gold = variants, grey = benchmarks)")
    fig.tight_layout(); fig.savefig(FIG / "variants_sharpe_vs_dd.png", dpi=160); plt.close(fig)

    w = results["RSPS (main)"].weights
    wm = w.resample("ME").mean()
    groups = {"Crypto": list(CRYPTO), "Indices & gold": ["SPX", "NDX", "NIFTY", "NIKKEI", "GOLD"],
              "Stocks": [s for s in TRAD if s not in ["SPX", "NDX", "NIFTY", "NIKKEI", "GOLD"]]}
    g = pd.DataFrame({k: wm[v].sum(axis=1) for k, v in groups.items()})
    g["Cash"] = (1 - g.sum(axis=1)).clip(lower=0)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.stackplot(g.index, *(g[c].values * 100 for c in g.columns), labels=g.columns, colors=[ORANGE, BLUE, GREEN, "#d5dbe1"])
    ax.set_ylim(0, 100); ax.set_ylabel("% of portfolio"); ax.legend(loc="upper left", ncol=4, fontsize=8)
    ax.set_title("Where the main strategy was invested (monthly average)")
    fig.tight_layout(); fig.savefig(FIG / "allocation.png", dpi=160); plt.close(fig)

    # ---- save
    out = {
        "as_of": str(inp.closes.index[-1].date()),
        "tables": {k: v.round(4).to_dict("index") for k, v in tabs.items()},
        "crash": crash.round(4).to_dict("index"),
        "deflated_sharpe": dsr,
        "bootstrap": boot,
        "current_weights": {k: round(float(v), 4) for k, v in w.iloc[-1].items() if v > 0},
    }
    (RES / "stage2.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    pd.to_pickle({"results": {k: (r.returns, r.weights, r.turnover) for k, r in results.items()}, "bench": bench},
                 ROOT / "data" / "_stage2_series.pkl")

    pd.set_option("display.width", 200)
    cols = ["cagr", "vol", "sharpe", "max_dd", "calmar", "worst_month", "turnover_per_yr", "invested"]
    for wname in ["test", "design", "full"]:
        print(f"\n===== {wname.upper()} =====")
        print(tabs[wname][cols].round(3).to_string())
    print("\n===== CRASH WINDOWS (total return) ====="); print(crash.round(3).to_string())
    print("\nDeflated Sharpe:", {k: round(v, 4) if isinstance(v, float) else v for k, v in dsr.items()})
    for k, v in boot.items():
        print(f"Bootstrap Sharpe diff {k}: {v['diff']:+.2f}  95% CI [{v['lo']:+.2f}, {v['hi']:+.2f}]  P(<=0)={v['p_le_0']:.3f}")
    print("\nCurrent weights:", out["current_weights"])


if __name__ == "__main__":
    main()
