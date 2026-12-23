# RSPS Trend System: 12 indicators, 20 assets, 3 markets

> **Independent personal project.** Built on my own initiative as a student. It was not commissioned by, done for, affiliated with or endorsed by any company or organisation named here. Company data is from public sources or is synthetic.

**Live dashboard (updated daily):** https://anbauj.github.io/rsps-trend-system/

<!-- hero -->
<img src="figures/equity_curves.png" alt="Growth of $1 vs benchmarks, net of costs; dotted line = start of the out-of-sample period" width="760">

*Growth of $1 vs benchmarks, net of costs; dotted line = start of the out-of-sample period.*

A relative-strength portfolio system (RSPS) with a multi-indicator trend filter, run on crypto, global stock indices and large US companies, then taken apart layer by layer to see what actually works.

```
Layer 1  MARKET REGIME     Is Bitcoin trending? Is the S&P 500?      -> may crypto / US stocks be held at all
Layer 2  ASSET TREND       12 indicator votes -> trend score in [-1, 1]  -> which assets are switched on
Layer 3  RELATIVE STRENGTH head-to-head ratio tournament              -> hold the top 4, inverse-vol weighted
```

## Key results (out of sample: 2018 to today, net of costs)

| | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| **RSPS (main)** | 61% | 1.37 | −39% |
| Equal-weight all 20 assets | 31% | 1.09 | −37% |
| S&P 500 | 13% | 0.62 | −34% |
| Bitcoin | 14% | 0.48 | −82% |

**Read these with care:**

- **One year did most of the work.** 2021 returned about +600% (the altcoin bull run). Without 2021, the 2018+ result is about 30% CAGR at a Sharpe of 0.99. That still beats equal-weight (16.5%, 0.68).
- **The regime gate is the most valuable layer.** Removing it drops Sharpe from 1.37 to 1.13 and deepens the max drawdown from −39% to −52%.
- **Checking crypto daily adds nothing measurable** compared with weekly. Checking everything daily is worse.
- **For stocks and indices, the gain is crash protection, not return.**
  - Without crypto, the system has a lower Sharpe than holding all 15 equally (0.63 vs 0.86).
  - It loses far less in crashes: −1% vs −16% in the 2022 bear, and −17% vs −31% in COVID.
- **Twelve indicators are really about 3.4.** Their votes are highly correlated.
  - The 12-vote score beats the 200-day average alone; the bootstrap interval excludes zero.
  - Grouping the indicators into families does not beat a plain average of the 12.
- **How sure can we be?**
  - Deflated Sharpe ratio, adjusted for the 15 variants tried: 0.998.
  - The Sharpe advantage over equal-weight is +0.28, but the 95% interval runs from −0.36 to +0.84, so it is not certain.

## Design choices that keep the test honest

- **Out-of-sample test.** Every rule was fixed using data before 2018: the indicator settings, the indicator families, the thresholds and the top-4 portfolio size. Only results from 2018 onward count as out of sample.
- **Textbook settings.** The indicators use standard parameters and were never optimised.
- **No survivorship in the stock list.** The "top companies" are the ten largest US companies at the end of 2014, frozen. Using today's ten largest would pick the winners in advance.
- **No look-ahead.** Signals at the close of day t trade at the close of day t+1, and tests check this.
- **Trading costs.** Crypto pays 10 bp per trade and equities 5 bp. NIFTY pays an extra 10 bp for India's securities transaction tax (STT).
- **Two speeds.**
  - An asset whose volatility rises above 45% (back below 35%) is checked daily and can step out to cash between Fridays.
  - Everything else changes only on Fridays.

## Run it

```bash
pip install -r requirements.txt
python run_stage1.py            # indicators: votes, redundancy, predictive tests
python run_stage2.py --rebuild  # backtest, 15 variants, benchmarks, robustness
python build_site.py            # docs/data.json for the dashboard
python -m pytest -q             # 55 tests
```

GitHub Actions reruns the whole pipeline every day at 01:30 UTC and commits the new dashboard data.

## Layout

```
src/rsps/universe.py    20 assets, frozen 2014 company list
src/rsps/data.py        Yahoo Finance download, USD conversion, cache
src/rsps/indicators.py  the 12 indicators as votes
src/rsps/scoring.py     trend score, head-to-head RS tournament
src/rsps/engine.py      two-speed portfolio backtest
src/rsps/pipeline.py    inputs, benchmarks, statistics (deflated Sharpe, block bootstrap)
docs/                   dashboard (GitHub Pages)
report/                 study PDF
```

Educational research only, not investment advice. Data: Yahoo Finance.
