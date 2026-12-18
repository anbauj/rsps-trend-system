"""Stage 1: indicator votes, redundancy, whipsaw, predictive content, volatility classes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rsps import analysis as A  # noqa: E402
from rsps.data import load_all  # noqa: E402
from rsps.indicators import trend_score  # noqa: E402
from rsps.universe import BY_SYMBOL  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
BLUE, ORANGE, GREEN, GOLD = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def main(refresh: bool = False):
    sys.stdout.reconfigure(encoding="utf-8")
    FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    prices = {s: A.drop_partial_today(df) for s, df in load_all(refresh).items()}
    votes = A.compute_votes(prices)

    corr = A.pooled_correlation(votes)
    n_eff = A.effective_number(corr)
    flips = A.flips_per_year(votes)
    spread_all, allf = A.forward_spread(prices, votes, period="all")
    spread_pre, _ = A.forward_spread(prices, votes, period="pre")
    spread_post, _ = A.forward_spread(prices, votes, period="post")
    buckets = A.score_buckets(allf[allf.index >= A.SPLIT])

    classes, vols = {}, {}
    for s, df in prices.items():
        c, v = A.vol_class(df, s)
        classes[s] = c
        vols[s] = v

    # ---------- figures
    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(corr.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(12), corr.columns, rotation=60, ha="right"); ax.set_yticks(range(12), corr.index)
    for i in range(12):
        for j in range(12):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if corr.values[i, j] > 0.6 else "black")
    ax.set_title(f"How alike are the 12 votes? Pooled correlation (effective number ≈ {n_eff:.1f} of 12)")
    fig.colorbar(im, fraction=0.04); fig.tight_layout(); fig.savefig(FIG / "vote_correlation.png", dpi=160); plt.close(fig)

    latest = pd.DataFrame({s: v.iloc[-1] for s, v in votes.items()}).T
    latest["SCORE"] = [trend_score(votes[s]).iloc[-1] for s in latest.index]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.imshow(latest.values.astype(float), cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(13), latest.columns, rotation=60, ha="right"); ax.set_yticks(range(len(latest)), latest.index)
    for i in range(len(latest)):
        for j in range(13):
            x = latest.values[i, j]
            ax.text(j, i, "" if pd.isna(x) else (f"{x:+.2f}" if j == 12 else f"{int(x):+d}"), ha="center", va="center", fontsize=7)
    asof = max(df.index[-1] for df in prices.values()).date()
    ax.set_title(f"Today's trend votes, close of {asof} (green = up, red = down)")
    fig.tight_layout(); fig.savefig(FIG / "current_votes.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, (lab, sp) in zip(axes, [("Design period (before 2018)", spread_pre), ("Test period (2018 onward)", spread_post)]):
        d = sp[sp.market == "all"].set_index("indicator")["t"].reindex(list(corr.columns) + ["score"])
        cols = [GOLD if k == "score" else (BLUE if v > 2 else "#9aa4af") for k, v in d.items()]
        ax.barh(range(len(d)), d.values, color=cols); ax.axvline(2, ls=":", c="k", lw=.8); ax.axvline(0, c="k", lw=.8)
        ax.set_yticks(range(len(d)), [("COMPOSITE SCORE" if k == "score" else k) for k in d.index]); ax.invert_yaxis()
        ax.set_title(lab); ax.set_xlabel("t-stat of next-week return, up-vote minus down-vote")
    fig.suptitle("Do the votes predict next week's return? (all 20 assets pooled, vol-normalised)")
    fig.tight_layout(); fig.savefig(FIG / "predictive_tstats.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    mk = ["crypto", "index", "stock"]; col = {"crypto": ORANGE, "index": BLUE, "stock": GREEN}
    labs = list(buckets.bucket.cat.categories) if hasattr(buckets.bucket, "cat") else sorted(buckets.bucket.unique())
    for k, m in enumerate(mk):
        b = buckets[buckets.market == m].set_index("bucket").reindex(labs)
        x = np.arange(len(labs)) + (k - 1) * 0.27
        ax.bar(x, b.mean_z, 0.27, yerr=1.96 * b.se, color=col[m], label=m, capsize=2)
    ax.set_xticks(range(len(labs)), labs); ax.axhline(0, c="k", lw=.8)
    ax.set_xlabel("composite trend score at signal time"); ax.set_ylabel("next-week return (vol units)")
    ax.set_title("Next-week return by trend score, test period 2018 onward (95% CI)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "score_buckets.png", dpi=160); plt.close(fig)

    # ---------- results JSON
    share_daily = {s: float((c == "daily").mean()) for s, c in classes.items()}
    out = {
        "as_of": str(asof),
        "n_effective": n_eff,
        "correlation": corr.round(3).to_dict(),
        "flips_per_year_median": flips.median().round(1).to_dict(),
        "spread_pre": spread_pre.round(4).to_dict("records"),
        "spread_post": spread_post.round(4).to_dict("records"),
        "buckets_post": buckets.assign(bucket=buckets.bucket.astype(str)).round(4).to_dict("records"),
        "share_daily_schedule": share_daily,
        "current_class": {s: c.iloc[-1] for s, c in classes.items()},
        "current_vol": {s: round(float(v.iloc[-1]), 3) for s, v in vols.items()},
        "current_votes": latest.round(3).where(latest.notna(), None).to_dict("index"),
    }
    (RES / "stage1.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")

    # ---------- console summary
    print(f"As of {asof}.  Effective number of independent indicators: {n_eff:.2f} of 12")
    print("\nMost similar pairs:")
    cu = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().dropna().sort_values(ascending=False)
    print(cu.head(6).round(2).to_string()); print("Least similar:"); print(cu.tail(4).round(2).to_string())
    print("\nFlips per year (median across assets):"); print(flips.median().round(1).sort_values().to_string())
    for lab, sp in [("PRE-2018", spread_pre), ("2018+", spread_post)]:
        print(f"\nPredictive t-stats {lab} (by market):")
        print(sp.pivot(index="indicator", columns="market", values="t").round(2).to_string())
    print("\nScore buckets 2018+:"); print(buckets.round(3).to_string())
    print("\nVolatility schedule now:")
    for s in prices:
        print(f"  {s:7s} vol {vols[s].iloc[-1]:.0%}  -> {classes[s].iloc[-1]:6s}  (daily {share_daily[s]:.0%} of history)")


if __name__ == "__main__":
    main(refresh="--refresh" in sys.argv)
