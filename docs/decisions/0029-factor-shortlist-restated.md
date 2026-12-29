# 0029 — Factor shortlist restated at the project cost

| Field | Value |
|---|---|
| Type | Decision |
| Area | strategy |
| Date | 2026-12-29 |
| Status | SUPERSEDED by 0031 |
| Note | Stage 1 report (0023); 0013 stands |

## What

Stage 1 of the January rebuild ran the factor shortlist through the backtest harness at
the project cost. 0013 (50 IWMO / 50 IWQU) stays in force: no arm displaces it on the
evidence the spec set out. But the mix has trailed ACWD and MSCI World over the last five
years, and that is stated here, not buried.

Operator, 2026-12-29, having seen these results: keep 50/50. This is the starting
portfolio: 50 IWMO / 50 IWQU on the strategy sleeve, IBTA as the cash sleeve, a $30k
reserve. Refinements come later (0030); the portfolio stays clear and simple until then.

## Why

0023 kept 0013 in force until stage 1 reported. The spec stated before the run that it
would restate 0013 and 0023 on the same funds and window, not add out-of-sample evidence.
It did.

## Evidence

Harness at commit 63f829a, clean tree. Spec
~/trade_data/ETFTrader/research/specs/factor_shortlist.toml: ten fixed-weight arms, nine
Irish UCITS funds plus BIL as risk-free. FMP dividend-adjusted closes fetched by the run,
2015-11-02 to 2026-12-24, staggered month-end offsets 0/5/10/15, 4 bps one way (project
cost model), 10 bps sensitivity. Pre-flight passed; its 12 shock days are the real market
days listed in 0013. Reproduced: two runs from fresh fetches, identical panel hash
(e2d44671…) and identical results.

CAGR, and the gap to ACWD, in pp a year. Bootstrap is P(active <= 0) against ACWD over the
full window (63-day circular blocks).

| Arm | Full CAGR % | Full vs ACWD | Full vs IWDA | 5y vs ACWD | 3y vs ACWD | Bootstrap |
|---|---|---|---|---|---|---|
| ACWD (benchmark) | 10.94 | 0.00 | -0.48 | 0.00 | 0.00 | |
| IWDA (MSCI World) | 11.42 | +0.48 | 0.00 | +0.40 | -0.14 | 11.5% |
| 50 IWMO / 50 IWQU (0013) | 11.87 | +0.93 | +0.46 | -0.66 | -0.04 | 22.1% |
| IWMO momentum | 12.50 | +1.56 | +1.08 | -0.77 | +1.94 | 20.8% |
| IWQU quality | 11.07 | +0.13 | -0.35 | -0.80 | -2.33 | 45.6% |
| 50 ACWD / 25 / 25 | 11.43 | +0.49 | +0.01 | -0.30 | +0.01 | 22.7% |
| 45 / 45 + 10 EIMI | 11.47 | +0.54 | +0.06 | -0.86 | -0.08 | 29.8% |
| Equal weight IWMO/IWQU/IWVL/MVOL | 10.63 | -0.31 | -0.79 | +0.30 | +0.54 | 68.5% |
| IWVL value | 10.32 | -0.61 | -1.09 | +5.53 | +6.95 | 56.4% |
| IFSW multifactor | 10.17 | -0.76 | -1.24 | +0.67 | +1.69 | 75.5% |
| MVOL min-vol | 7.80 | -3.13 | -3.61 | -3.65 | -5.45 | 90.3% |
| IWSZ mid-cap equal weight | 7.73 | -3.21 | -3.69 | -3.41 | -4.13 | 97.2% |

Trailing windows: 5y from 2021-12-24, 3y from 2023-12-27, both to 2026-12-24. Against
MSCI World the 0013 mix is -1.07pp over 5 years and +0.10pp over 3. At 10 bps the mix is
+0.93pp over ACWD on the full window.

What the table says: the 0013 mix's full-window lead comes from before 2020 (pre-2020
+1.95pp, post-2020 +0.32pp over ACWD) and it has lagged for the last five years. Value,
the worst factor before 2020, leads the last five years by +5.5pp. Leadership has
rotated, so the trailing ranking is no better a guide than the full-window one; choosing
value now would repeat the selection bias that 0013 carries. The equal-weight factor mix,
the portfolio held without hindsight, loses to ACWD on the full window.

Runs: ~/trade_data/ETFTrader/research/runs/2026-12-29_160752_factor-shortlist/ and
2026-12-29_160827_factor-shortlist/ (report.txt, results.csv, manifest.json; trailing
windows from trailing.py and trailing.txt in the first, identical on the second).

## Consequences and next test

The strategy question moves to out-of-sample evidence (0028). Stage 1
gives no evidence-based reason to change the holdings, and no evidence that the tilt is
earning its keep now. 0019 stays open; the half-yearly live score it sets out is the test.
