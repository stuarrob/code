# Research backlog

Open research questions, in priority order, each with the test that would settle it.
Known defects live in the technical investment document's true-state section (§10), not
here.

## Governing rules

- **No magical thinking on the knobs.** Every numeric parameter in
  [configs/etf_smart_beta.toml](../configs/etf_smart_beta.toml) — factor weights, position
  count, weight bounds, drift threshold, stop distances, lookback windows — must trace to
  published research or to a backtest recorded in the technical investment document. A
  parameter whose provenance is "seemed reasonable" belongs on this list.
- **Where research runs.** Scripts, notebooks and intermediate panels live in the research
  workspace, `~/trade_data/ETFTrader/research/`, never in the repo. A number that reaches a
  document names its script and panel there, and passes `scripts/preflight_backtest.py`
  first.
- **Cadence.** The top item is revisited semi-annually.

---

## 1. Backtest the strategy that actually runs (P0)

**Why:** the backtests score three factors (momentum, quality, low volatility); the live
strategy scores four, with value at 15%. Until value is in the backtest, no backtest
describes the live system. This also completes the factor-weight calibration: the
walk-forward in TID §6 kept 35/30/20/15 on the three-factor backtest only.

**Test:** add value to the rolling-score backtest, re-run the walk-forward and the
random-selection null on the current FMP panel, and pre-flight both.

**Known bias:** the fundamentals cache is a snapshot with no history, so a value backtest
built on it applies today's yields to past dates (look-ahead). Source point-in-time yields,
or state the bias beside every number.

## 2. Reproduce the numbers whose scripts were lost (P0)

**Why:** TID §3.4 (curation versus selection), §4 (factor quintiles and the factor-ETF
control) and §6 (walk-forward) came from scripts that were never committed and no longer
exist. The panels they ran on are archived in `research/2026-09-14_archived/`. A number
nobody can reproduce fails pre-flight gate 5.

**Test:** rewrite the three analyses in the research workspace, re-run them on the archived
panels and confirm the published numbers; then re-run on the current FMP panel.

## 3. A rules-based universe instead of the hand-written list (P1)

**Why:** the curated list is a larger decision than the factor model (TID §3). The operator
decided on 2026-09-12 to screen by rules and redo the backtests.

**Preconditions — done 2026-09-15** (`~/trade_data/ETFTrader/research/2026-09-15_phase1/`,
see its `NOTES.md`): leverage detector rebuilt with tests (39/40 recall, 0 false positives on
a known set); profiles fetched for 4,837 of 5,042 symbols; point-in-time rules universe
built at 188 month-ends — 917 equity funds at 2026-09-14 against 641 curated, recovering
SPYM, QQQM, VT, VXF. Pre-flight G2/G3 pass on the rules panel; G1/G4 await a scores cache.

**Tested 2026-09-15** (phase 2 and 3 in the same folder, all arms pre-flight G1–G4 PASS):
- Momentum-only, top 30 equal-weight: curated-equity 11.7%/yr vs rules 11.2% — the wider
  universe does not help momentum (−0.5pp, t −0.7). Both beat 100% of random draws; both
  trail SPY (−1.8pp, t −0.95); a cluster cap halves return.
- The current three-factor strategy: rules universe 10.0%/yr vs curated 8.1% without a
  stop (+1.9pp, Sharpe 0.61 vs 0.57, drawdown −34% vs −26%); on the rules universe it
  matches ACWI (−0.4pp, t −0.2). The 10% GTC trailing stop costs 3.4–3.6pp/yr in every
  universe and window and makes the strategy significantly worse than ACWI (t −2.1).
  No-re-entry changes nothing.

## 4. Replace the factors that are not what they are named (P1)

**Why:** "quality" is a price-based Sharpe blend and "value" is dividend yield (TID §4,
§10). Replace value with the fund's own published classification, and test a cluster or
asset-class bucket cap on selection.

**Test:** quintile monotonicity and effective independent bets for each replacement against
the current definitions, pre-flighted.

## 5. Cost model realism (P2)

The cost model in [src/backtesting/costs.py](../src/backtesting/costs.py) uses fixed bps
for spread and slippage. Real IB fills on thin international ETFs may differ materially.

**Test:** compute realised against modelled cost on the last N fills from the execution
audit log; update the model if the gap would change optimiser choices.

## 6. Stop-loss parameterisation (P2)

The 12% entry stop and 10% trailing stop are round numbers, the class of magic constant the
rules forbid, and the entry stop is never placed (TID §10).

**Test:** rerun the backtest across a grid of (entry, trailing) pairs and check whether the
current values sit on the Sharpe / drawdown frontier.

## 7. Rebalance frequency versus drift threshold (P3)

**Test:** turnover-cost sensitivity of bimonthly-plus-5%-drift against quarterly, under a
realistic cost model.

---

## Standing caveats

- **Fixing the price data did not fix concentration.** The cause is the factor
  definitions (TID §10, defect 3).
- **The adjusted feed carries residual unadjusted corporate actions** (for example the
  iShares Morningstar funds on 2020-05-04). The hygiene screen drops them, and audit check C
  proves that on every run.
- **Survivorship.** The panel holds funds that exist today, so levels are flattered.
  Comparisons between arms are fair; absolute numbers are not.

## Completed

- Factor efficacy (TID §4) and walk-forward of the weights (TID §6), 2026-09-12. The results
  stand in the document, but see item 2.
- Price basis: the live strategy and the backtests share the FMP dividend-adjusted basis
  (2026-09-15).
