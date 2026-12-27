# CLAUDE.md — ETFTrader

> **REVIVED 2026-12-27 (operator decision; reverses the 2026-10-02 dormancy).** ETFTrader
> is again the system the portfolio is run from; SmartBeta is not built. The webapp is to
> be cleaned up (dead and old code removed — git is the archive), made to work end to end
> and to place trades itself. Mandate: a simple long-only ETF strategy benchmarked against
> ACWI, held in Irish-domiciled UCITS ETFs; no leverage until the operator says so.
> Trailing stops stay off unless they pass a re-test on the chosen strategy. **Strategy
> (operator decision 2026-12-27): vanilla global beta, 100% ACWD** (SPDR MSCI ACWI UCITS,
> IE00B44Z5B48, LSE USD line), which is also the benchmark; IBTA (short Treasuries) is
> held as a cash sleeve a rebalance never trades, until the operator chooses to spend
> most of it on the strategy. Defined in `configs/etf_smart_beta.toml`. Factors, then
> long-short and leverage, are possible later adaptations, each a deliberate policy change
> with its own evidence (long-short replaces rule 8, never bypasses it). Until the cleanup checkpoint passes, the app is NOT safe
> to send orders: the 2026-12-27 audit found five critical order-path defects. The
> `app.py:213` crash was removed with the old sidebar; four remain (Apply ignores the
> typed port and defaults to live 4001; duplicate send on a second click; retry resends
> the full quantity after a partial fill; options/futures keyed as stock). `.env` targets the LIVE
> gateway (4001); there is no paper account. Live trailing stops placed by the operator
> exist and must be reconciled before any sale.

Project rules for ETFTrader. Read this fully before making non-trivial changes. Ask if
anything here conflicts with what the user requests.

The universal standard — first principles, operating standard, claims, iterations and
checkpoints, workflow, document writing, quant code style — lives in `~/.claude/CLAUDE.md`
and `~/.claude/rules/`, and applies here in full. That kit is its own git repo; a machine
without it runs this repo with half its rules.

## What this repo is

A Python 3.10+ quantitative ETF trading project. Real money flows through this code
via Interactive Brokers, so correctness and conservatism matter more than cleverness.

**Data (operator decision 2026-09-15):** prices come from **FMP only** — a
dividend-adjusted (total-return) panel of the policy's funds, refreshed from the applet,
which locks loading until prices reach the last completed session. **Interactive Brokers is the account and
the broker**: snapshot, proposals, orders, trailing stops, fills. It is not a price source.
Local data lives in `~/trade_data/ETFTrader/` and never in git; research scripts, notebooks
and archived panels live in `~/trade_data/ETFTrader/research/`.

Layout:
- [app.py](app.py) — the live Streamlit portfolio applet (ADR-0001). The system starts here.
- [configs/](configs/) — strategy config (`etf_smart_beta.toml`)
- [src/](src/) — the package. All reusable logic lives here.
  - [src/backtesting/](src/backtesting/) — the transaction cost model proposals use
  - [src/data_collection/](src/data_collection/) — FMP prices (`fmp_prices.py`) and the
    trading-day calendar filter (`series_hygiene.py`)
  - [src/portfolio/](src/portfolio/) — policy, strategy (targets and drift), price load
    (`pipeline.py`), proposals and stop plan, execution, IB state, LLM narration
  - [src/utils/](src/utils/) — shared helpers (logging, market hours)
- [scripts/](scripts/) — repo checks (`audit_claims.py`, `preflight_backtest.py`)
- [tests/](tests/) — pytest suite
- [docs/](docs/) — strategy documents (`.tex` and their compiled PDFs), ADRs, research
  backlog, `etftrader.sty`
- [.claude/rules/](.claude/rules/) — path-scoped project rules (index at the end)

Config: [pyproject.toml](pyproject.toml), [pytest.ini](pytest.ini),
[environment.yml](environment.yml), [.env.example](.env.example).

## The repo is the trading system and its proof. Nothing else.

Every tracked file must pass one of four tests, and you must be able to say which:

1. the live app reaches it (`app.py` imports it, directly or transitively);
2. it tests something the live app reaches;
3. it is a tool that builds the system's data or checks the repo;
4. it is a document or a rule the operator reads.

A file passing none of these stays outside the repo — the session scratchpad if it is
disposable, the research workspace (`~/trade_data/ETFTrader/research/`) if it backs a
number in a document — never in `src/`, `scripts/` or `docs/`. That includes code that
works and is tested but is not wired in: correct and unused is still clutter, and it reads
as part of the system when it is not.

**No parked code (operator decision 2026-12-27).** The FX-options and leveraged sleeves,
kept as parked ideas since 2026-09-15, were deleted; [docs/PARKED_IDEAS.md](docs/PARKED_IDEAS.md)
records what they did and what a revisit needs. They return only after a base long-only
strategy is running.

**Text only.** Git tracks source text: code, tests, config, `.tex` and `.md`. The one binary
exception is the compiled strategy PDFs in `docs/`. Notebooks, figures, panels, caches and
run output stay out; audit check E enforces it.

Exploratory scripts are scratchpad work by default. A script that answered a
question has done its job — the answer belongs in the document, the script does
not belong in the repo. If the question reopens, re-run it on current data
rather than resurrecting stale machinery. `scripts/audit_claims.py` checks
reachability, so this is enforced rather than remembered.

## Pre-flight — the six gates

The universal rule (no result is reported until it has passed pre-flight) is enforced
here by `scripts/preflight_backtest.py`, run on the exact inputs with its output attached.
The script automates gates 1–4; gates 5 and 6 are procedural. Gates 1 and 4 apply only
to a strategy that scores a universe; for the live fixed-weight strategy run the script
with `--fixed-weights`, which declares that and skips them by name, never by omission.
This rule exists because on 2026-09-12 every headline result in the repo
turned out to be wrong, and none of the failures were visible at the point of
reporting: the quality and volatility factors had returned NaN at every rebalance date
for thirteen years and been silently replaced by a constant; the price cache spliced
raw onto dividend-adjusted data and nobody compared a single close against an outside
source; the universe held a fund decayed to $0.0003 that momentum then ranked in the
top 30; a benchmark was quoted from a different data basis than the strategy. The
pre-flight gates, each of which would have caught one of those:

1. **Factor coverage.** Every factor scores ≥ 50% of the universe at ≥ 90% of
   rebalance dates. A factor that is NaN gets ranked as a constant by the integrator —
   that is a silent failure, and the check is the only thing that surfaces it.
2. **Data basis.** Strategy and benchmark come from the *same* price panel, and the
   panel's basis (raw vs dividend-adjusted, source, splice-free) is stated in the
   result. Every date on which the cross-section moves more than 4% in median absolute
   terms is listed and each is explained (real market day, or data defect).
3. **Universe hygiene.** No dead, frozen, stub or noise series; no leveraged or inverse
   fund; the exclusion list and its reasons are in the result.
4. **Cache freshness.** A scores cache is used only if its rebalance schedule matches
   what the current panel would produce; otherwise it is recomputed. Caches keyed on
   data that cannot verify their source are deleted before a validation run.
5. **Reproduction.** A number is "verified" only after it has been reproduced from
   scratch — caches deleted, script re-run — and the two agree. A number that has been
   produced once is a draft.
6. **Provenance.** Every number in a document names the script, the panel, the universe
   size and the factor coverage it came from. "From the July run" is not provenance.

## Claims audit

`scripts/audit_claims.py` checks the claims standard mechanically and exits non-zero:
(A) decorative config, (B) exceptions no test asserts, (C) impossible price moves the live
basis guard would let through, (D) code no live path reaches and orphan
figures and data, (E) binaries tracked in git. It runs at every checkpoint, before the commit.
**Act on what it reports rather than explaining it away.**

## Trading-safety rules (read carefully)

Always loaded, deliberately not path-scoped: order construction can appear anywhere.

This codebase places real orders. Treat the following as safety-critical:

- **IB order and account code:** [src/portfolio/execution.py](src/portfolio/execution.py),
  [src/portfolio/ib_state.py](src/portfolio/ib_state.py) and the applet's Send step.
- **Order construction** anywhere — side, quantity, order type, time-in-force, account.
- **Stop-loss and trailing-stop logic** in [src/portfolio/](src/portfolio/).

Rules:

1. **Default to the paper-trading port.** Verify the IB connection target before running
   any order-sending path. Never silently switch from paper to live — a switch is a
   deliberate, commented, user-confirmed action.
2. **Stop-loss and order-construction changes require explicit unit tests** that pin the
   trigger condition or the exact order payload. "Looks right" is not acceptable.
3. **Don't refactor execution code without explicit user approval**, even if it looks ugly.
4. **Fail loudly** in the trading path. Never `try/except: pass` around an order — if
   something is wrong, the right behavior is to halt, not to skip a fill silently.
5. **A bad price series halts the run; it is never dropped or filled.** `collect_prices`
   raises if a policy fund is missing from the panel (`MissingFundError`), if any fund
   moves more than 50% in a session (`RawPriceBasisError`), or if any fund's last print is
   more than 7 days old (`StalePriceDataError`). With two funds there is no tolerance:
   a bad series is one the account holds. This replaces the factor-coverage and universe
   hygiene rules of 2026-09-12 (quality and volatility had returned NaN for thirteen years
   behind a `fillna(0.5)`; a fund decayed to $0.0003 reached the top 30); that machinery
   was deleted with the scored universe and is in git at `ca9e932`. Do not catch these
   exceptions; do not loosen a threshold to make a run pass.
6. **The tradable set is the policy's named funds, chosen by ISIN.** Nothing enters the
   account that is not a holding in `configs/etf_smart_beta.toml`; everything else is
   sold. LSE tickers clash with US ones (LSE "ACWI" is a sterling line), so a fund is
   identified by ISIN and priced from its FMP `.L` series. Adding a fund is a policy
   change with its own evidence, never an edit to make a trade go through.
7. **Nothing about strategy performance is asserted without pre-flight.** See Pre-flight
   above. `scripts/preflight_backtest.py` must pass on the exact inputs.
8. **The account is long-only for now; no stop may exceed the shares held.** The
   operator may move to long-short later (stated 2026-09-15). That is a deliberate policy
   change that replaces this invariant — short targets, buy-stops on shorts, margin
   limits — never a bypass of it. Until then: every proposal
   carries a stop plan (`proposal.plan_stops`): stops that would exceed post-trade
   holdings are cancelled before any sale, by the API client that placed them, and the
   remaining shares are re-covered; shorts are covered to flat. `validate_long_only`
   runs in `propose_trades` and again in `execute_proposal` before any order, and a sale
   whose stop cannot be cancelled is skipped. The snapshot must call `reqAllOpenOrders()`
   — without it a fresh connection sees none of the stops earlier sessions placed. This
   exists because on 2026-09-15 sells had left their stops in place: 67 funds carried more
   stop shares than holdings and three stops had fired into shorts (EWH, FAAR, IMOM). Do
   not bypass the invariant, and do not attach a stop to a buy IB did not accept. Pinned
   by `tests/test_portfolio/test_long_only.py`.

## Where the other rules live

| File | Loads when Claude touches | Covers |
|---|---|---|
| `~/.claude/CLAUDE.md` | always | principles, operating standard, claims, checkpoints, workflow |
| `~/.claude/rules/documents.md` | any `.tex`, `.sty`, `.md` | six writing rules, house style, palette, charts |
| `~/.claude/rules/quant-code.md` | any `.py`, `.ipynb` | Python style, quantitative correctness |
| [.claude/rules/python.md](.claude/rules/python.md) | `src/`, `scripts/`, `tests/`, `app.py` | project logger, base classes, cost model |
| [.claude/rules/testing.md](.claude/rules/testing.md) | `src/`, `tests/`, `scripts/`, `app.py` | markers, IB mocks, coverage targets |
| [.claude/rules/documents.md](.claude/rules/documents.md) | `docs/` | TID as system of record, `etftrader.sty`, tracked PDFs, no live positions |
| [.claude/rules/tooling.md](.claude/rules/tooling.md) | `pyproject.toml`, `pytest.ini`, `environment.yml`, CI and lint config | ruff / mypy / pre-commit / CI backlog — also read when asked to set up tooling |
