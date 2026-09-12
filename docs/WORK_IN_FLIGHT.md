# Work in flight — parked 2026-09-12, 21:50

Resume point for the universe and data-basis work. **The headline result is in section "2. Curation-versus-selection" below.** Everything below is on disk;
nothing is committed. Read `docs/TECHNICAL_INVESTMENT_DOCUMENT.pdf` §10 (true
state) for the standing picture, and this file for what was mid-flight.

---

## What was being done, and why

The live applet was scoring on **raw** prices. Two defects, both now fixed in the
data but not yet reflected in the backtests:

1. **Unadjusted forward splits.** VGT read −87% in one session on 2026-04-17,
   VUG −83%, MGK −80%, HDV −80%, IWF and VO −75%. VGT's true twelve-month return
   is +36%. The whole large-cap growth complex sat in the 0.6th percentile of
   momentum, last of 577.
2. **No dividend adjustment.** Momentum measured price return where every
   backtest measured total return — understating each fund by its yield
   (IDV 5.1pp, AMLP 4.8pp, SCHD 2.0pp).

The backtests themselves were on a clean adjusted panel and stand. What was
broken was the link: validated config and running config were on different data.

Then a second, larger question opened. The universe is a **hand-written
whitelist** of ~734 tickers (`comprehensive_etf_list.py`, last edited
2025-10-05). It cuts 2,226 mechanically eligible funds to 578, so ~74% of the
opportunity set is removed by one human judgement, and the factor model then
picks 30 of the survivors. **The operator's decision: remove the whitelist, screen
by rules, and redo the backtests.**

---

## Done and verified

| Item | State |
|---|---|
| Adjusted panel fetched and installed | `processed/etf_prices_adjusted.parquet`, 4,450 × 4,251, 2009-01-02 → 2026-09-11, 252 rows/yr |
| Pipeline prefers it over raw | `_resolve_cached_prices`, basis beats recency |
| `RawPriceBasisError` guard | Fires on load if a panel looks raw |
| Leverage detector (behavioural) | `src/data_collection/leverage_detector.py`, 38/39 caught, 0 false positives, 9 tests |
| Split screen in hygiene | `series_hygiene.flag_unhealthy_series`, reason `split(...)`, 3 tests |
| Rules universe module | Written but **untested and unwired, so it is NOT in the repo** — it sits in the session scratchpad as `research_scripts/rules_universe.py`. It comes back with tests, or not at all. |
| Claims audit | `scripts/audit_claims.py`, exits non-zero, found 3 decorative policy fields |
| Backtest re-run on new panel | `docs/research/2026-09-adj_multi_regime_grid.csv`, pre-flight PASSED on the 614-fund screened panel |
| Document | v10.0, 16 pages, 0 overfull — has §3 universe and §10 true state |
| Tests | 315 passed, 5 xfailed |

Backtest deltas, live weights, old 644-fund panel → new 4,251-fund panel:

| Window | Old CAGR | New CAGR | Old vol | New vol |
|---|---|---|---|---|
| Full | 9.37% | 9.84% | 12.07% | 12.22% |
| 5 year | 11.42% | 10.40% | 12.74% | 12.63% |
| 3 year | 20.50% | 18.55% | 12.60% | 12.30% |

---

## In flight when parked

### 1. Fund profile fetch — RESUMABLE, 749 of 4,251 done

Checkpoints every 250 to `processed/fund_profiles.parquet` and **skips symbols
already cached**, so just rerun it:

```bash
python scripts/build_fund_profiles.py --tickers-file docs/research/2026-09_profile_tickers.txt
```

Roughly 60 minutes remaining at ~50/min. `assetClass` is coming back at 100%
coverage with "Leveraged/Inverse" and "Commodities" as explicit values — this is
what unblocks everything below.

### 2. Curation-versus-selection decomposition — COMPLETED, and it is the headline

`docs/research/figures_src/curation_vs_selection.py`, results in
`docs/research/2026-09_curation_vs_selection.csv`, chart at
`docs/img/curation_vs_selection.png`. 133 monthly rebalances, 2011-01 → 2026-08,
point-in-time eligibility, 5 bps/side.

| Arm | CAGR | Vol | Sharpe | Max DD |
|---|---|---|---|---|
| A. all 4,019 eligible, equal weight | 8.38% | 13.29% | 0.56 | −31.4% |
| B. all 613 curated, equal weight | 8.86% | 13.86% | 0.58 | −31.4% |
| C. curated + factors, top 30 (live-ish) | **7.36%** | 12.26% | 0.52 | −30.3% |
| D. curated + random 30 (200 draws, mean) | 7.90% | 14.09% | 0.51 | −31.5% |
| SPY | 14.10% | 17.04% | 0.78 | −33.7% |
| ACWI | 10.34% | 16.98% | 0.58 | −33.5% |

```
curation effect  B - A = +0.48%/yr
factor effect    C - D = -0.54%/yr
the live top-30 beats 21% of 200 random draws
```

**Neither step adds return.** The hand-written list is worth about half a point a
year. The factor selection *costs* about half a point a year against picking 30
at random from the same list, and sits in the bottom quartile of random draws.
Holding all 613 curated funds equal-weight beats the factor top-30 by 1.5pp/yr.

What the factor model *does* deliver is risk reduction: 12.26% vol against
14.09% for random, and the shallowest drawdown of any arm. That is consistent
with the document's existing verdict — a conservative low-volatility portfolio,
not smart beta — but it is much starker than the document currently states.

**Caveat that must be cleared before this goes in the document.** Arm C uses the
three-factor cache with *equal* weights, not the live four-factor 35/30/20/15.
It is indicative, not the live strategy. Fixing the three-versus-four-factor gap
(next step 4) and rerunning this is the single highest-value remaining task.

---

## Next steps, in order

1. **Finish the profile fetch** (command above).
2. **Validate the exclusion vocabulary.** `rules_universe.EXCLUDED_ASSET_CLASSES`
   was written against a 500-fund sample. Check it against the full
   `assetClass` value counts before trusting it, and write its tests — the
   module currently has none, which by the repo's own rule makes it unfinished.
3. **Rerun the decomposition once arm C is the real four-factor strategy** (see
   step 4). The current numbers are indicative only.
4. **Get value into the backtest.** The scores cache holds only momentum,
   quality and volatility; live runs four factors at 35/30/20/15. Until this is
   fixed, no backtest describes the live system — same species as the July
   defect. `multi_regime_diagnostic.py` does not load fundamentals.
5. **Run the rules universe against the 578 baseline.** Expect ~925 funds at
   assets > $500m and fee < 75 bps. Pre-flight both, then report. The existing
   evidence went *against* widening (narrow won all six pairings) but that test
   used 1,560 funds screened on dollar volume alone, a materially worse set.
6. **Then the deferred items:** replace the price-based "quality" factor (it is
   a Sharpe ratio, 0.77 correlated with momentum, and the strongest driver of
   selection at 0.81); replace "value" (it is dividend yield — use the profile
   label, the operator's point that funds publish a brochure); add a cluster or
   bucket cap on selection.
7. **Update the document** once the numbers are stable.

---

## Removed 2026-09-12

`docs/research/arena/` deleted at the operator's request — three harnesses, three
round packets, three losing strategy files, 252K. Only
`docs/research/figures_src/strat_trend_r4.py` was kept, moved next to the two
figure scripts that load it to rebuild the leveraged document's chart; their
hardcoded paths now resolve relative to themselves. Never committed, so this is
not recoverable from git. The conclusions survive in
`docs/LEVERAGED_STRATEGY_DOCUMENT.pdf` §6.2 and in memory.

---

## Data files kept, and why

- `processed/etf_prices_adjusted.parquet` — the live total-return panel.
- `processed/adj_panel_dollarvol.parquet` — dollar volume for the same funds.
  Needed for the point-in-time liquidity screen in the rules universe; not yet
  wired in, which is why the audit flags it.
- `processed/adj_screened_prices.parquet` — the 614-fund screened panel the
  backtest traded and pre-flight was run against. Keep until the backtest is
  rebuilt on the rules universe.
- `processed/smartbeta_research_prices.parquet` and the `2026-09-clean` score
  caches — the provenance for the numbers currently in the document. Do not
  delete before those numbers are re-run.

---

## Standing caveats not to lose

- **Fixing the data did not fix the concentration.** Effective independent bets
  went 1.7 → 2.1 of 30; correlation with a plain value fund 0.949 → 0.928. The
  cause is the factor definitions, not the optimiser and not the splits.
- **The adjusted feed is not perfect.** Residual unadjusted corporate actions
  remain — the iShares Morningstar funds show −67% to −83% on 2020-05-04, NORW
  +60% in 2010. The hygiene screen catches them; do not trust the feed blindly.
- **Survivorship.** The panel holds funds that exist today, so every level is
  flattered. Comparisons between arms are fair; absolute numbers are not.
- **Three decorative policy fields** await a decision: `tax_status`,
  `robustness_penalty`, `turnover_penalty`. The audit reports them every run.
- **83 files staged, nothing committed.** `git add -A` was run at park time;
  the commit was deliberately left to the operator. `git reset` to unstage.
