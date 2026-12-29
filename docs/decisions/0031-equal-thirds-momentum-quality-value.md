# 0031 — Equal thirds momentum, quality, value; IBTA invested

| Field | Value |
|---|---|
| Type | Decision |
| Area | strategy |
| Date | 2026-12-29 |
| Status | Active |
| Note | Supersedes 0013, 0014 and 0029's decision to keep 50/50; 0029's results stand |

## What

- **Holdings:** one third each IWMO (world momentum, IE00BP3QZ825), IWQU (world quality,
  IE00BP3QZ601) and IWVL (world value, IE00BP3QZB59). LSE USD lines. Benchmark ACWD.
- **IBTA** is no longer a cash sleeve. The next proposal sells it into the three funds.
- **Cash reserve** $30k. A planned withdrawal is kept on top of it.
- **Unchanged:** 5-point drift band, no stops, no leverage, long-only.

## Why

The operator wants a factor portfolio with a small, real edge over the benchmark and far
less in cash. This reverses the same-day choice in 0029 to keep 50/50.

Thirds is chosen for steadiness, not a higher return. Value tends to pay when momentum and
quality do not. On paper portfolios the gap to the market is smaller than for 50/50, but it
varies much less. That is steadiness against the market, not smaller losses: total
volatility and drawdowns are about the market's. In the funds themselves the edge is not proven.

## Evidence

**The funds.** Harness, 4 bps one way, FMP dividend-adjusted closes, 2015-11-02 to
2026-12-24, pp a year:

| | 50/50 | Thirds |
|---|---|---|
| CAGR % | 11.87 | 11.48 |
| vs ACWD | +0.93 | +0.54 |
| vs MSCI World (IWDA) | +0.46 | +0.06 |
| vs ACWD, before / after 2020 | +1.95 / +0.32 | +0.12 / +0.79 |
| 5y vs ACWD / IWDA | -0.66 / -1.07 | +1.50 / +1.09 |
| 3y vs ACWD / IWDA | -0.04 / +0.10 | +2.39 / +2.53 |
| Tracking error / information ratio, vs ACWD | 4.83 / 0.19 | 3.77 / 0.14 |
| Max drawdown % | -32.25 | -33.40 |
| Bootstrap P(active <= 0), vs ACWD / IWDA | 22.1% / 33.5% | 30.9% / 48.2% |
| Rolling 3y windows ahead of ACWD | 82% | 60% |

The 5- and 3-year gains are value's recent run, which was known before this mix was
chosen. They are not clean evidence for it.

**Paper portfolios.** French developed-market big caps, before fund costs, against the
market, pp a year. The last column is a tilt whose weights are reset yearly from the
trailing three years:

| Window | 50/50 | Thirds | 3-year tilt |
|---|---|---|---|
| 1994-01 to 2026-10 | +1.58 | +1.22 | +1.42 |
| Information ratio, same window | 0.32 | 0.44 | 0.42 |
| 1994-01 to 2014-09, before the funds | +1.72 | +1.46 | +1.46 |
| 2003-01 to 2014-09 | +0.45 | +0.31 | +0.69 |
| Last 5 years | +0.41 | +2.49 | +2.30 |
| Last 3 years | -0.12 | +2.80 | +2.49 |
| Max drawdown %, 1994-2026 (market -53.62) | -49.95 | -53.76 | -52.39 |
| Bootstrap P(active <= 0), 1994-2026 | 3.6% | 0.6% | 0.6% |

- Thirds is not shown to return more than 50/50: P(thirds - 50/50 <= 0) is 69%.
- The tilt is not adopted. P(tilt - thirds <= 0) is 30%, and it beats only 73% of random
  yearly rankings.

**Provenance.** Funds: spec ~/trade_data/ETFTrader/research/specs/thirds_check.toml; runs
~/trade_data/ETFTrader/research/runs/2026-12-29_164000_thirds-check and
2026-12-29_164431_thirds-check, identical results, the second at commit ad0f548 on a clean
tree. Both reuse the panel fetched by run 2026-12-29_160752_factor-shortlist; pre-flight
passed, shock days as listed in 0013. Trailing windows: trailing.txt in the first run,
from trailing.py in the 160752 run.
Paper: ~/trade_data/ETFTrader/research/2026-12-29_french/edge_test.py, edge_run1.txt and
edge_run2.txt (identical), edge_preflight.txt (passed). Its
shock-day list is built for daily data; on this monthly panel it flags 127 months, which
are ordinary large market months (the market and the three factor series move together), as in 0028.

## Consequences and next test

- About 93% of the account is in equities once migrated, after the withdrawal. The mix's
  worst fall was 33% in the funds since 2015-11 (daily), and 54% on the paper portfolios
  since 1994 (monthly data), the same as the market. Plan for the larger one.
- 0014 waited for a tested transfer out of the account before IBTA was sold. Selling IBTA
  now is the operator's decision; that transfer has not yet been confirmed.
- IWVL has not yet been resolved at IB. Step 6 "Check every contract with IB" must pass
  before any send.
- 0019 stays open and is scored on this mix from its first day. 0030 stays open for other
  refinements; the bar is this mix, ACWD and MSCI World, net of costs.
