# 0033 — What this book is for, and the first improvement to test

| Field | Value |
|---|---|
| Type | Decision |
| Area | strategy |
| Date | 2026-12-29 |
| Status | Active |
| Note | Builds on 0031 (the holdings stand) and 0024 (the first idea to test) |

## What

**Purpose** (operator, 2026-12-29):

> Own world shares through momentum, quality and value. Aim to beat the world index modestly
> over ten years or more. Accept falls as big as the market's. Trade a few times a year. Add
> one improvement at a time, only after it beats the simple version in a fair test.

**The base: three funds, one third each.** They stay put while ideas are tested beside them.

| Fund | Owns | Index it follows |
|---|---|---|
| IWMO | Shares that have been rising | MSCI World Momentum |
| IWQU | Highly profitable, stable companies | MSCI World Sector Neutral Quality |
| IWVL | Cheap shares | MSCI World Enhanced Value |

Rebalance only when a fund drifts 5 points from its third. No stops, no leverage. The
benchmark is ACWD.

## Why

The long history supports these factors, though the premium was largest before 2003 (0028).
The operator wants a simple portfolio built on that evidence, to be improved over time.

## Evidence

Equal thirds against the market, percentage points a year:

| Data | Full period | Last 5 years | Last 3 years |
|---|---|---|---|
| Paper, US, from 1974 | +1.79 | +3.42 | +4.29 |
| Paper, developed markets, from 1994 | +1.22 | +2.49 | +2.80 |
| The three funds against ACWD, from 2015-11 | +0.54 | +1.50 | +2.39 |
| The three funds against MSCI World (the fund IWDA), from 2015-11 | +0.06 | +1.09 | +2.53 |

- **Expect 0 to 0.5 points a year** over ACWD. That is a judgment, not a measurement: paper
  results are before fund costs, and the funds' own record does not prove an edge (0031).
- **The recent years flatter it.** They are mostly value's run, known before the mix was chosen.
- **The worst fall** was 33% in the funds and 54% on paper since 1994, about the same as the market.
- **Two side effects:** the funds hold no emerging markets, which ACWD does, and Micron is 6.5%
  of the mix against 1.0% of MSCI World (holdings at 2026-12-24).

Sources: 0031, 0032 and the files they name; US 5- and 3-year figures from
~/trade_data/ETFTrader/research/2026-12-29_weights/run1.txt; holdings from
~/trade_data/ETFTrader/research/2026-12-29_valuations/holdings.py (holdings.txt). Borrowing
rate: interactivebrokers.com margin rates page, as quoted by a web search on 2026-12-29; larger
loans are cheaper, so 1.50% is on the high side for the extra 50%.

## Consequences and next test

**First improvement to test: a stronger tilt, using long-short (0024).** Keep the three funds,
buy more of them with borrowed money, and sell the same amount of a world index future. Market
exposure stays about the same and the factor bet grows. An extra 50% would make the past gap to
MSCI World, good or bad, about 1.5 times as large before costs.

| Part of the test | Fixed before it is run |
|---|---|
| Sizes | Extra 25% and extra 50%, each judged on its own |
| Must beat | Equal thirds, on the same data |
| Yearly cost of the extra part | 1.50% borrowing above cash (IBKR's rate on the first $100k), 0.25% fund fee on the paper data, 0.05% to roll the future (assumed, no source); 4 bps on every trade |
| What is sold short | The US market, the developed market, and the MSCI World fund IWDA, matching each data set |
| Data, monthly, all weights reset monthly | US from 1974 and developed markets from 1994, both to 2026-10; the three funds from 2015-11 to 2026-12 |
| Passes if | Yearly return beats thirds in all three data sets, and in both halves of the long two (split at 2000 and at 2010); the chance the gain is luck is under 10% in both long ones (one-sided bootstrap, 12-month blocks); the worst fall is no more than 5 points deeper in any of the three |

- **Expect it to struggle.** The extra part must beat what is sold short by about 1.8 points a
  year on paper, or 1.55 in the funds, just to cover its costs. The past figures above are 1.79,
  1.22 and 0.06. The test
  confirms that properly and shows what borrowing rate would make it work. Cheaper rates (0.5%
  and nothing above cash) are reported too but can't earn a pass.
- **Why this first:** factor rotation needs new information, because nine weighting rules on
  past returns and valuations did not reliably beat thirds (0032). This idea needs no forecast.
- **What it can't do:** it makes the same bet bigger, not more reliable. If the factors
  disappoint, it loses more.
- **It is a paper test only.** Running it would need new records replacing the long-only rule
  (0004) and the no-leverage rule (0008).
- **After it:** factor rotation with new information (0026), then the leveraged Nasdaq and bond
  strategy (0020). One at a time.
