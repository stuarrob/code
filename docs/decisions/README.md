# Decision records — ETFTrader

One file per record. Together they are the project's memory: what was decided, what was
rejected, what is still open, and the ideas worth testing. If a decision is not recorded
here, it has not been made. CLAUDE.md points here, and every session reads this index.

## Record types

| Type | Use it for |
|---|---|
| Decision | A choice the operator made (a strategy, a fund, a sleeve, an architecture). |
| Standing rule | A constraint every piece of work must respect (long-only, evidence standard). |
| Rejected | Something tested and turned down, with the numbers, so it is not re-proposed blind. |
| Open question | Something we do not know yet, and the test that would settle it. |
| Idea | A direction worth testing later, and what it would need first. |

## How records are kept

1. **Record as we go.** When the operator decides, rejects or wonders about something,
   a record is written in the same pass as any change it governs. "Record this" from the
   operator means a new file here.
2. **One file, one record,** named `NNNN-short-slug.md`, numbered in order, using the
   template below. Areas: strategy, data, execution, risk, tax, architecture, process.
3. **Never rewrite a record's substance.** A reversal is a new record that names the one
   it supersedes; the old one's status becomes `SUPERSEDED by NNNN`. An open question
   that gets answered is closed by the record that answers it.
4. **Evidence is a path or a commit,** never "from the earlier run". A strategy record
   carries its null and its pre-flight (0018).
5. **A request that contradicts an active record stops the work.** Claude names the
   record and what it protects, then waits.
6. **The index below is updated with every new record.**

## Panel supervision (0015)

Work runs in stages: plan, build, checkpoint. The panel reviews at two gates; each
reviewer owns one question and signs off or blocks.

| Reviewer | Owns |
|---|---|
| Hedge fund investor | Is every claim of return or risk tested against the honest null and stated truthfully? |
| Smart-beta PM | Is the implementation faithful: funds, weights, costs, rebalance rule, benchmark basis? |
| Bank software engineer | Is the order path safe: pinned payloads, fail loudly, IB mocked, no silent live switch? |
| Consultancy partner | Is the scope what the operator asked for, the plan staged, the output clear and short? |

1. **Plan gate**, before any build of more than one file: one row per change and the
   test that pins it. The operator approves.
2. **Checkpoint gate**, before any commit: the checkpoint list in `~/.claude/CLAUDE.md`
   (claims audit, non-slow tests, `.tex` recompile, pre-flight on any reported number,
   stale-text sweep), then one independent review of the diff against the four questions,
   by a fresh Sonnet subagent given the diff rather than Claude's conclusions. Blocking
   findings are fixed or put to the operator, and the verdict goes in the review log.
3. **The operator approves every commit and every order.** No order is sent without the
   operator approving that exact proposal in the same session.

## Template

```markdown
# NNNN — Title

| Field | Value |
|---|---|
| Type | Decision / Standing rule / Rejected / Open question / Idea |
| Area | strategy / data / execution / risk / tax / architecture / process |
| Date | YYYY-MM-DD |
| Status | Active / Open / SUPERSEDED by NNNN / Closed by NNNN |

## What
## Why
## Evidence
## Consequences and next test
```

## Index

| # | Type | Area | Date | Title | Status |
|---|---|---|---|---|---|
| [0001](0001-git-holds-source-text-only.md) | Standing rule | process | 2026-09-14 | Git holds source text only | Active |
| [0002](0002-fmp-prices-ib-broker-only.md) | Decision | data | 2026-09-15 | Fmp prices ib broker only | Active |
| [0003](0003-bad-price-series-halts.md) | Standing rule | data | 2026-09-15 | Bad price series halts | Active |
| [0004](0004-long-only-stops-never-exceed-holdings.md) | Standing rule | risk | 2026-09-15 | Long only stops never exceed holdings | Active |
| [0005](0005-cash-neutral-proposals.md) | Standing rule | risk | 2026-07-10 | Cash neutral proposals | Active |
| [0006](0006-no-trailing-stops.md) | Decision | risk | 2026-09-15 | No trailing stops | Active |
| [0007](0007-etftrader-revived.md) | Decision | process | 2026-12-27 | Etftrader revived | Active |
| [0008](0008-mandate-long-only-ucits-acwi-no-leverage.md) | Standing rule | strategy | 2026-12-27 | Mandate long only ucits acwi no leverage | Active |
| [0009](0009-tax-migrate-to-irish-ucits.md) | Decision | tax | 2026-12-27 | Tax migrate to irish ucits | Active |
| [0010](0010-parked-code-deleted.md) | Decision | process | 2026-12-27 | Parked code deleted | Active |
| [0011](0011-rejected-rotation-and-trend-gate.md) | Rejected | strategy | 2026-12-27 | Rejected rotation and trend gate | Active |
| [0012](0012-strategy-100pct-acwd.md) | Decision | strategy | 2026-12-27 | Strategy 100pct acwd | SUPERSEDED by 0013 |
| [0013](0013-strategy-50-iwmo-50-iwqu.md) | Decision | strategy | 2026-12-27 | Strategy 50 iwmo 50 iwqu | SUPERSEDED by 0031 |
| [0014](0014-ibta-cash-sleeve-and-reserve.md) | Decision | risk | 2026-12-27 | Ibta cash sleeve and reserve | SUPERSEDED by 0031 |
| [0015](0015-panel-supervision.md) | Standing rule | process | 2026-12-27 | Panel supervision | Active |
| [0016](0016-order-path-limit-orders-and-guards.md) | Decision | execution | 2026-12-27 | Order path limit orders and guards | Active |
| [0017](0017-rewrite-in-place-multi-strategy.md) | Decision | architecture | 2026-12-27 | Rewrite in place multi strategy | Active |
| [0018](0018-evidence-standard-for-strategy.md) | Standing rule | strategy | 2026-12-27 | Evidence standard for strategy | Active |
| [0019](0019-is-the-factor-edge-real.md) | Open question | strategy | 2026-12-27 | Is the factor edge real | Open |
| [0020](0020-leveraged-nasdaq-bond-sleeve.md) | Idea | strategy | 2026-12-27 | Leveraged nasdaq bond sleeve | Open |
| [0021](0021-default-live-port-target-in-red.md) | Standing rule | execution | 2026-12-27 | Default live port target in red | Active |
| [0022](0022-rebuild-mainstream-in-the-new-year.md) | Decision | strategy | 2026-12-27 | Rebuild mainstream in the new year | Active |
| [0023](0023-mainstream-means-factor-long-only-etfs.md) | Decision | strategy | 2026-12-27 | Mainstream means factor long-only ETFs | Active |
| [0024](0024-long-short-factor-extension.md) | Idea | strategy | 2026-12-27 | Long-short factor extension | Open |
| [0025](0025-alpha-strategies-as-sleeves.md) | Idea | strategy | 2026-12-27 | Alpha strategies as sleeves | Open |
| [0026](0026-factor-rotation.md) | Idea | strategy | 2026-12-27 | Factor rotation | Open |
| [0027](0027-backtest-harness-in-the-repo.md) | Decision | architecture | 2026-12-27 | Backtest harness in the repo | Active |
| [0028](0028-factor-premium-out-of-sample.md) | Decision | strategy | 2026-12-29 | Factor premium out of sample: modest, largest before 2003 | Active |
| [0029](0029-factor-shortlist-restated.md) | Decision | strategy | 2026-12-29 | Factor shortlist restated at the project cost | SUPERSEDED by 0031 |
| [0030](0030-refine-toward-recent-evidence.md) | Idea | strategy | 2026-12-29 | Refine the base toward recent evidence | Open |
| [0031](0031-equal-thirds-momentum-quality-value.md) | Decision | strategy | 2026-12-29 | Equal thirds momentum, quality, value; IBTA invested | Active |
| [0032](0032-variable-weights-and-stronger-funds-rejected.md) | Rejected | strategy | 2026-12-29 | Variable factor weights and stronger factor funds: tested, not adopted | Active |
| [0033](0033-purpose-of-the-book.md) | Decision | strategy | 2026-12-29 | What this book is for, and the first improvement to test | Active |
| [0034](0034-stronger-tilt-long-short-rejected.md) | Rejected | strategy | 2026-12-29 | A stronger factor tilt using long-short: tested, not adopted | Active |

## Review log

| Date | Checkpoint | Verdict | Blocking findings and how they were closed |
|---|---|---|---|
| 2026-12-27 | Stage 3: order path rebuild (records 0016, 0021) | First review BLOCKED (engineer, partner); second review BLOCKED on one item; passed after its fix | First review: (1) resting orders invisible, so a rebuilt proposal could sell twice: halt on any working non-stop order; (2) retry repeatable: one retry per send; (3) retry skipped account checks: fresh snapshot, holdings, cash and reserve checks; (4) stale dry-run preview: tied to the proposal by fingerprint; (5) UI rerun could abort a send: callback cannot stop it; (6) non-USD positions: halt; (7) guard tests missing: added, including app-level; (10, 11) evidence and claims corrected in 0013, 0016, 0017 and CLAUDE.md. Second review: (A) a working order crashed tabs 5-7: caption no longer calls the guard, AppTest added; (B) a refused retry used up the retry: only a retry that placed an order counts; (C) an old send could be retried after a newer one: refused. Not changed, fail safe: wire cash ignored at send; unheld funds priced off the last FMP close. 165 non-slow tests pass; claims audit clean. |
| 2026-12-27 | Records 0022-0027; harness in the repo (CLAUDE.md test 3) | BLOCKED (investor); engineer, PM and partner signed off; passed after fixes | (1) 0023 said only the 50/50 mix beat ACWD: false, IWMO, IWQU, IWDA, B1 and M2 also did; corrected, with P(active <= 0) 22% and post-2020 +0.32pp added. (2) 0025 claimed short-horizon picks failed their nulls: they were dropped unscored; corrected, and the unreproducible Sep 2026 factor work labelled context, not evidence. Non-blocking, also fixed: 0009's W-8BEN open item closed by 0022; 0026 no longer cites a rule not in the repo; 0018 says how the new rule bears on 0011's rejections. All table figures in 0023, C1 figures in 0026 and AQR t-stats in 0024 checked against the run files. |
| 2026-12-27 | Backtest harness (record 0027): engine, metrics, spec, runner, tests | First review BLOCKED (investor, engineer, partner); second review BLOCKED (engineer, partner) on three test gaps; passed after their fix | First review: (1) a gap in the risk-free series read as a zero rate: now halts; (2) tests passed with broken metrics: known-answer tests added, 16 deliberate code breaks now each fail a test; (3) the FMP refresh wrote to the live app's cache: run folder only, tested; (4) any `--panel` was labelled dividend-adjusted: basis must be declared and is reported as unverified, and the live 50% guard runs on every panel. Second review: MaxDD from a global peak, a POST window computed from the start, and a bootstrap Sharpe without rf all passed the tests: each now fails one. Also fixed: the 50% guard runs again after the gap fill (a jump across a missing print had passed); the report header shows the first return date. Reproduction on the archived panel at 5 bps matches every fixed-weight arm of factor_run1.txt and followup_run1.txt (237 cells within 2e-14 of factor_results.csv). 189 non-slow tests pass; claims audit clean. |
| 2026-12-27 | Backtest harness, third review (after commit e763fb6) | All four signed off; no findings | Process note: e763fb6 was committed and pushed, on an operator-approved command, while this review was still running, so the row above recorded "passed" before it was true. This review then confirmed the three test gaps closed (each mutation fails a test; the post-fill 50% guard is pinned), 189 non-slow tests pass, claims audit clean. Reproduction rerun from the clean commit: ~/trade_data/ETFTrader/research/runs/ (latest reproduce-0023; manifest git_commit e763fb6, git_dirty false). |
| 2026-12-29 | Harness: cut the panel at the last completed session; date-proof stale-panel test | All four signed off | No blocking findings. The review found a pre-existing date-dependent test (`test_stale_panel_halts` failed when today minus 16 days was a weekend): fixed in the test only. Non-blocking, not changed: the cut uses run time, so a saved panel re-fed later can keep an intraday row (refetch instead); dropped rows go to the console only. Also found, pre-existing, live path: `refresh_ticker` can cache an intraday bar as a close; fixed in its own checkpoint. 190 non-slow tests pass; claims audit clean. |
| 2026-12-29 | Live price path: never cache an unfinished session's bar (`fmp_prices.refresh_ticker`) | All four signed off | No blocking findings. Non-blocking, not changed in this commit: (1) funds not held are now limit-priced off the previous close, so a buy may rest unfilled after a rise of over 50bp (fail safe); (2) if the legacy refetch fails, a cached partial bar stays in the panel and the status still calls it current; (3) a pre-fix partial bar dated exactly the expected session counts as current until the next overlap check; (4) removing the cut on the rescale-refetch path fails no test; (5) pre-existing: an app.py message says loading halts for failed funds while cached data still loads. Live caches checked: they end 2026-12-24 and hold no partial bar. 193 non-slow tests pass; claims audit clean. |
| 2026-12-29 | Live price path: refuse to load a panel ending after the last completed session | All four signed off | No blocking findings. Closes the earlier non-blocking gap (a failed self-heal refetch left a partial bar loadable): `price_data_status` now refuses it, and Refresh replaces it. A test now pins the cut on the rescale-refetch path. Fixed before commit, at review: the module and `price_data_status` docstrings, and the app warning ("out of date" for a too-new panel). Residual, not changed: a partial bar cached before 63f829a and dated exactly the expected session passes until the next overlap check; the live panel ends 2026-12-24 and holds none. 195 non-slow tests pass; claims audit clean. |
| 2026-12-29 | Records 0028-0030 | BLOCKED twice; all four signed off on the third pass | First: (1) 0028 had a sign error: it said the funds trail the paper portfolios by about 1.4pp/yr, but IWMO beat its paper portfolio by 1.14pp; the mix gap is +0.29pp (s.e. 1.11), not distinguishable from zero; conclusion, table and next test rewritten from capture.py. (2) 0029 said ten UCITS funds: nine plus BIL. Second: "decaying" overstated 0028 (+2.74, +0.45, then +1.23pp): now "modest, largest before 2003", with every window quoted. The wrong 1.4pp figure had been given to the operator in chat and was corrected there. |
| 2026-12-29 | Record 0031: equal thirds IWMO/IWQU/IWVL, IBTA invested, $30k reserve (config, tests, app caption, CLAUDE.md) | BLOCKED (investor, partner); PM and engineer signed off; all four signed off on the second pass | (1) 0031 gave the mix's worst fall as 33%, which is the funds since 2015-11 only: the 54% fall on paper portfolios since 1994 added. The 33% had been given to the operator in chat and was corrected there. (2) "Two funds" left in CLAUDE.md rule 5 and ADR-0001: now three. Not changed: the optional cash-sleeve code stays, unused by the shipped policy; removing it touches the order path and needs the operator's approval. |
| 2026-12-29 | Cash-sleeve code removed (operator approved; unused since record 0031) | All four signed off | No blocking findings. `strategy_snapshot` is now `checked_snapshot`: same two guards, snapshot unchanged. Non-blocking, not changed: (1) no test fails if the guard call is removed from the app's propose step (the send step still halts, and is pinned); (2) the position guard in retry is not pinned by a test; (3) a policy file that still has a `[cash_sleeve]` section is ignored without an error, and that fund would be sold (the shipped policy has none). |
| 2026-12-29 | Three guard gaps closed: retry and propose guards pinned by tests; a policy file with an unknown section halts the load | All four signed off | No blocking findings. Closes the three non-blocking items in the row above; each new test fails when its guard is removed. Non-blocking, not changed: only top-level sections are checked, so an extra key inside a known section still loads silently. |
| 2026-12-29 | Record 0032: variable factor weights and stronger factor funds, tested and not adopted | BLOCKED (investor); PM, engineer and partner signed off; all four signed off on the second pass | Wording, no number changed: (1) it said all rules were fixed before any result; true of the first seven, the other tests were designed after those results; (2) "valuation looks good only lately" was false: no consistent sign, now shown by half; (3) the optimising finding left out developed markets, where quality-heavy mixes were steadier: now shown for all three data sets. The operator had been told "optimising backfires" in chat; corrected there. |
| 2026-12-29 | Record 0033: purpose of the book, and the first improvement to test | BLOCKED twice (investor; PM on the first pass); all four signed off on the third pass | First: (1) it said selling a future pays for the extra funds: it raises no cash, so the loan is now stated; (2) "1.5 times the gap to the market" is true against MSCI World, not ACWD; (3) costs and short legs were not fixed; (4) pass marks were loose. Second: the futures roll cost had no source: now labelled an assumption. The first two errors had been given to the operator in chat and were corrected there. The test script was checked against the page before any run. |
| 2026-12-29 | Record 0034: stronger factor tilt using long-short, tested and not adopted | BLOCKED (investor); PM, engineer and partner signed off; all four signed off on the second pass | Wording, no number or verdict changed: (1) it blamed borrowing alone, but in the US the 1.50% is below the 1.79 gap: it is all the costs together; (2) the futures-cost sentence tested nothing: it now says the verdict holds at zero; (3) it named a cash rate the script does not use. The operator had been told (1) in chat; corrected there. |
