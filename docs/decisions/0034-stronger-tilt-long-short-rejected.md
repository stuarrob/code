# 0034 — A stronger factor tilt using long-short: tested, not adopted

| Field | Value |
|---|---|
| Type | Rejected |
| Area | strategy |
| Date | 2026-12-29 |
| Status | Active |
| Note | Runs the test fixed in 0033; tests one form of 0024; the holdings of 0031 stand |

## What

Equal thirds (0031) stays. Adding an extra 25% or 50% of the three funds with borrowed money,
against a short world index future of the same size, fails the pass marks set in 0033.

## Why

Borrowing, the fund fee, the futures roll and trading together cost more than the extra factor
return. The null is plain equal thirds.

## Evidence

Change in yearly return against equal thirds, pp, after the costs fixed in 0033 (1.50%
borrowing above cash, 0.25% fund fee on paper data, 0.05% futures roll, 4 bps on trades). The
halves split at 2000 and 2010.

| | US, 1974-01 to 2026-10 | Developed, 1994-01 to 2026-10 | Funds, 2015-11 to 2026-12 |
|---|---|---|---|
| Extra 25%: full period | -0.08 | -0.20 | -0.45 |
| first / second half | 0.00 / -0.15 | -0.07 / -0.32 | not required |
| 5y / 3y | +0.33 / +0.50 | +0.11 / +0.14 | -0.18 / +0.12 |
| Extra 50%: full period | -0.16 | -0.40 | -0.90 |
| first / second half | 0.00 / -0.31 | -0.15 / -0.64 | not required |
| 5y / 3y | +0.64 / +1.00 | +0.22 / +0.27 | -0.38 / +0.22 |
| P(gain <= 0), extra 25% / 50% | 68% / 68% | 94% / 94% | 92% / 92% |
| Worst fall deeper by, extra 25% / 50% | 0.22 / 0.45 | 0.33 / 0.67 | 0.40 / 0.81 |
| Extra 50%, borrowing at 0.5% above cash | +0.40 | +0.15 | -0.35 |
| Extra 50%, borrowing at the cash rate | +0.68 | +0.42 | -0.07 |
| Break-even borrowing rate above cash, extra 50% | +1.21% | +0.77% | -0.13% |

- **Marks failed, both sizes:** return in all three data sets; both halves and the luck test in
  the two long ones. **Mark passed:** worst fall no more than 5 points deeper.
- **Cheaper borrowing turns the paper results positive, not the funds'.** Since 2015-11 they beat the short leg
  (IWDA) by 0.03 a year in this monthly test, so there was almost no edge to enlarge.
- **Limits.** No cash rate is used: the future is assumed to earn exactly the rate the loan is
  priced over, and any gap between that and IBKR's benchmark is not modelled. IBKR charges less on loans above
  $100k, so 1.50% is on the high side for the larger size. The 0.05%
  futures cost is assumed; even at zero the verdict would not change. Fund prices end
  2026-12-24, so the last month is partial. Shorting IWDA, which has its own 0.20% fee, slightly
  flatters the fund column. Break-even covers return only, not the other marks.

**Provenance.** ~/trade_data/ETFTrader/research/2026-12-29_weights/longshort_test.py;
ls_run1.txt and ls_run2.txt (identical), first run after 0033 was committed (961c16c). French files
as in 0032; fund prices FMP dividend-adjusted, panel of run 2026-12-29_164431_thirds-check.
Pre-flight passed on all three (preflight_LS_*.txt). The months it flags are large market
months: its list is built for daily data.

## Consequences and next test

- No change to `configs/etf_smart_beta.toml`. 0004 and 0008 stand.
- 0024 stays open for other forms, such as shorting the weak side of a factor. Revisit this form
  only if borrowing falls well below 0.77% above cash and the funds show an edge over MSCI World.
- Operator, 2026-12-29: run equal thirds as a simple passive strategy for about six months
  before anything more complex. The next idea (0026) waits for that.
