# 0032 — Variable factor weights and stronger factor funds: tested, not adopted

| Field | Value |
|---|---|
| Type | Rejected |
| Area | strategy |
| Date | 2026-12-29 |
| Status | Active |
| Note | Tests ideas 0026 and 0030; the holdings and weights of 0031 stand |

## What

Equal thirds (0031) stays. Nine rules that vary the weights were tested, and none reliably
beats it. Stronger or smaller-company versions of the factors were tested too, and none is
adopted.

## Why

Operator, 2026-12-29: "can we alter this so that we have variable weights that better capture
the factor weightings ... what can we do to find the optimal result for weights here?"

The null is equal thirds. Every rule sets its weights each December from past data only and
holds them for a year. The first seven rules were fixed before any result was seen. The two
valuation rules and the stronger-fund tests were designed after those results, and each was
fixed before its own.

## Evidence

**1. Variable weights.** Return against equal thirds, pp a year, after 4 bps on trades between
the three. US is 1974-01 to 2026-10, developed markets 1994-01 to 2026-10 (it includes the
US, so the two overlap), the three funds 2018-01 to 2026-12-24.

| Rule | US | Developed | Funds |
|---|---|---|---|
| Balance each factor's risk (36 months) | -0.21 | -0.23 | -0.41 |
| Best past information ratio ("optimal") | -0.15 | -0.58 | -1.02 |
| Half optimal, half thirds | -0.07 | -0.29 | -0.47 |
| Rank on the last 12 months | -0.15 | +0.06 | +0.21 |
| Rank on the last 36 months | -0.19 | +0.20 | -0.34 |
| Rank on the last 60 months, losers first | 0.00 | not run | not run |
| Cut momentum after a market fall | -0.02 | -0.02 | -0.15 |
| Valuation, switch between value and quality | -0.23 | -0.03 | -0.15 |
| Valuation, in proportion | -0.04 | +0.12 | -0.12 |
| *Perfect foresight, not achievable* | *+2.60* | *+2.27* | *+2.88* |
| Chance that luck alone gives a best rule this good | 98% | 79% | 92% |

- **Size of the shifts:** ranked rules hold 1/2, 1/3, 1/6. The market-fall rule cuts momentum
  to 1/6. Valuation moves up to 1/6 between value and quality.
- **Optimised weights do not carry forward reliably.** The yearly optimised rule lost to thirds
  in all three data sets. Best fixed mix of one half, scored in the other half against thirds:

| Data | Best mix of the first half | In the second half | Best mix of the second half | In the first half |
|---|---|---|---|---|
| US | 1/2 mom, 1/4 qual, 1/4 val | +1.00 vs +1.20 | 3/4 qual, 1/4 val | +0.79 vs +2.01 |
| Developed | 1/6 mom, 1/2 qual, 1/3 val | +0.75 vs +0.73 | 1/12 mom, 2/3 qual, 1/4 val | +1.31 vs +1.49 |
| Funds | 1/3 mom, 2/3 qual | 0.00 vs +1.51 | all value | -4.16 vs -0.15 |

  Mean return over the market, pp a year. In developed markets the quality-heavy mixes were
  steadier: their information ratios out of sample were 0.48 against 0.36 and 0.60 against 0.52,
  for about the same return or less. The US and the funds do not confirm it.
- **Valuation has no consistent sign.** Switch / proportional rule against thirds, by half: US
  -0.40 / -0.24, then -0.07 / +0.16; developed +0.48 / +0.39, then -0.56 / -0.16; funds -0.98 /
  -0.92, then +0.78 / +0.78. The last five years look good (+1.14 US, +0.91 developed, +1.08
  funds), but the rule has favoured value almost without a break since 2009, so that is value's
  recent run, not timing skill.
- **Limits of the valuation test:** French publishes valuations only for the US value and
  quality portfolios used here. Momentum stayed at a third, and the US signal was used for
  all three data sets.

**2. Stronger portfolios on paper.** Equal thirds, before fund costs, against the current
design (large companies, top 30% on each factor), pp a year:

| Version | US, all | US, 2000-06 on | Developed, all | Developed, 2010-06 on |
|---|---|---|---|---|
| Purer: largest companies, top 20% | -0.04 | +0.21 | +0.27 | +0.62 |
| Small companies, all three factors | +2.81 | +1.90 | +1.56 | -1.01 |
| Small-company value only | +0.78 | +0.51 | +0.59 | -0.23 |

Small companies paid most over the long run: P(gain <= 0) is 1.6% in the US and 13.2% in
developed markets. But they trailed in developed markets after 2010, and over the last five years
the all-small version trailed by 6.01 (US) and 3.97 (developed). It also fell further, and
its fund costs would be higher.

**3. Real funds,** against IWMO/IWQU/IWVL over the same months, pp a year:

| Mix | Window | Full | 5y | 3y |
|---|---|---|---|---|
| Xtrackers versions (XDEM, XDEQ, XDEV) | 2015-07 on | +0.26 | +0.12 | +0.28 |
| IWVL replaced by US small value (USSC) | 2015-03 on | +0.24 | -1.67 | -3.39 |
| JPM global multi-factor alone (JPGL) | 2019-08 on | -2.11 | -2.22 | -4.40 |
| IWVL replaced by Avantis global small value (AVGS) | 2024-11 on | -4.11 | too short | too short |

- The Xtrackers gap is small and not proven (P(gain <= 0) 12.5%).
- **The live funds are not visibly weaker than the paper factors:** they trail the same mix on
  paper by 0.24 a year, with a standard error of 1.07 (2014-11 to 2026-10).

**4. The factors themselves.** On paper, before fund costs, thirds beats the market by 1.79 a year in the US
(P(<= 0) below 0.1%) and 1.22 in developed markets (0.5%). In the funds it is +0.70 since
2018 (27%).

**Provenance.** ~/trade_data/ETFTrader/research/2026-12-29_weights/: weights_test.py (run1.txt,
run2.txt identical) and strength_value_test.py (sv_run1.txt, sv_run2.txt identical). French
files hashed in raw/sha256.txt and raw25/sha256.txt; fund prices FMP dividend-adjusted. All six
pre-flights passed. The months they flag are large market months. The daily fund panel flags
the days listed in 0013 from 2015-08-24, except 2016-06-24, plus 2022-01-24, a broad market
fall.

**Data defect.** FMP quotes XDEQ and XDEV in US cents instead of pence on a few days in 2014,
2015, 2017 and 2023, which shows as moves of up to 60%. Those days are blanked. The first run,
before the fix, is kept as sv_draft_with_bad_xtrackers_prices.txt. Pre-flight did not catch
it: it looks for days when most funds move together, not for one fund's bad price. The live
app halts on a one-day move above 50%, so it would catch the 2015 errors but not the smaller
ones (19-37% in 2014, 2017 and 2023). The funds we hold are different lines and show no such jumps.

## Consequences and next test

- No change to `configs/etf_smart_beta.toml`.
- A new weighting rule needs new information, not another formula on past returns. Trying more
  formulas on the same data raises the odds of adopting luck.
- Small-company factors are the one version with long-run support. Revisit if a low-cost
  global small-company fund builds a longer record; AVGS had 26 months at this test.
- 0019 stays the live test: score the portfolio against ACWD and MSCI World each half-year.
- 0026 and 0030 stay open for rules that use new information.
