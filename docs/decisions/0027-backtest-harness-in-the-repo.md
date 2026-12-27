# 0027 — Backtest harness in the repo

| Field | Value |
|---|---|
| Type | Decision |
| Area | architecture |
| Date | 2026-12-27 |
| Status | Active |
| Note | Narrows 0001: research output stays out; the harness itself goes in |

## What

The backtest harness that tests every strategy against its null, with pre-flight, is
tracked in the repo and unit-tested like the rest of the system. Its run output (result
tables, panels, figures) stays out of git, in `~/trade_data/ETFTrader/research/`, cited
by path from the decision record it backs. One-off analysis scripts stay out too.

## Why

Every strategy is tested as it arises (0018), so the harness is reusable machinery the
system's decisions depend on, not a disposable script. Kept in the repo it is versioned,
reviewed and tested, and a record's numbers can be reproduced from a commit.

## Evidence

Operator decision 2026-12-27. CLAUDE.md "The repo is the trading system and its proof",
test 3.

## Consequences and next test

Built in stage 1 of the January rebuild (0022). It uses the same FMP dividend-adjusted
panel as the live app (0002) and the project cost model, and calls
`scripts/preflight_backtest.py`. A strategy record cites the harness commit and the run's
output path.
