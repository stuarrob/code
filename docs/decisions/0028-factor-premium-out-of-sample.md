# 0028 — Factor premium out of sample: modest, largest before 2003

| Field | Value |
|---|---|
| Type | Decision |
| Area | strategy |
| Date | 2026-12-29 |
| Status | Active |
| Note | Evidence for 0013 and open question 0019 |

## What

The long-only momentum and quality premium has modest support out of sample, gross of
costs, and it was largest before 2003. The funds show no measurable shortfall against
the paper portfolios, but eleven years is too short to rule one out. 0013 stays as a bet
with long-run support, not a proven edge.

## Why

0013 was chosen on 2015-2026 fund data, so its backtest is in sample. A test on data
before the funds existed checks whether the premium is real; a comparison over the
overlap checks whether the funds capture it.

## Evidence

Ken French developed-market data (from the 202610 Bloomberg build), monthly
value-weighted USD returns with dividends, paper portfolios gross of all costs. Momentum
is big caps in the top 30% on 12-2 momentum; quality is big caps in the top 30% on
operating profitability, the nearest French sort to MSCI Quality. Market is Mkt-RF + RF.
The mix is 50/50, rebalanced monthly. Design fixed before the run.

| Window | Mix vs developed market, pp/yr | Bootstrap P(active <= 0) |
|---|---|---|
| 1990-11 to 2014-09 (out of sample) | +1.63 | 6.3% (12-month blocks) |
| 1990-11 to 2002-12 | +2.74 | |
| 2003-01 to 2014-09 | +0.45 | |
| 2015-11 to 2026-10 (overlap with the funds) | +1.23 | |
| Trailing 5 years, 2021-11 to 2026-10 | +0.41 | |
| Trailing 3 years, 2023-11 to 2026-10 | -0.12 | |

Out of sample, momentum alone was +2.11pp and quality alone +1.00pp, and the mix won
79% of rolling 3-year windows.

Calibration, 2015-11 to 2026-10 (132 months). Gap is paper minus fund, so a negative gap
means the fund did better:

| Paper vs fund | Correlation | Gap, pp/yr | Standard error |
|---|---|---|---|
| Momentum vs IWMO | 0.95 | -1.14 | 1.45 |
| Quality vs IWQU | 0.97 | +1.72 | 1.15 |
| Market vs IWDA | 0.98 | -0.18 | 0.83 |
| 50/50 mix vs 50/50 funds | 0.97 | +0.29 | 1.11 |

IWMO beat its paper portfolio and IWQU lagged its own; on the mix they nearly cancel. No
gap differs from zero at two standard errors. Over the same months the paper mix beat its
market by +1.23pp/yr and the fund mix beat IWDA by +0.70pp/yr. The gaps combine fees,
trading costs and MSCI's different method, which this test cannot separate.

Pre-flight passed. Its shock-day list (G2) is built for daily data and flags 125 of 432
months, all large market months (for example 1998-08, 2008-10, 2020-03); it is not
informative here. The basis check that matters is the calibration above: the French
market tracks IWDA at 0.98. Reproduced from scratch, identical output. Raw files hashed.

~/trade_data/ETFTrader/research/2026-12-29_french/: french_test.py, french_run3.txt
(cited), capture.py and capture.txt (gaps, standard errors, trailing windows), raw/ (Developed_3_Factors, Developed_6_Portfolios_ME_Prior_12_2,
Developed_6_Portfolios_ME_OP; sha256 e9e4d446…, fe807226…, 8ccbbd5e…). Calibration
panel: ~/trade_data/ETFTrader/research/runs/2026-12-29_160752_factor-shortlist/panel.parquet.
AQR's long-short factors (0013: momentum t 3.4, quality t 3.8) agree that the premium
exists; they do not test long-only capture.

## Consequences and next test

The open doubt is the size of the premium now, not a known fund shortfall. On paper it was
+2.74pp/yr in 1990-2002, +0.45pp in 2003-2014 and +1.23pp in 2015-2026 (the window 0013
was chosen on, so in sample), with +0.41pp over the last five years and -0.12pp over the
last three: smaller than before 2003 and uneven, not a steady decline. If fund cost is examined, IWQU is the
one to look at: compare it with its own MSCI index. 0019 stays open.
