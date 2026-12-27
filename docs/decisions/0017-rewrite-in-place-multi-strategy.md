# 0017 — Rewrite in place multi strategy

| Field | Value |
|---|---|
| Type | Decision |
| Area | architecture |
| Date | 2026-12-27 |
| Status | Active |

## What

ETFTrader is rewritten in place into a clean, simple project: one simple strategy to embellish over time, a webapp to execute trades, and capacity for more than one strategy. A leveraged strategy (e.g. Nasdaq-100 plus bonds) can be added later: the rewrite builds the capacity for it, and the strategy itself stays off.

## Why

The work to date is treated as a dry run. Leverage stays governed by 0008 and US listings by 0009.

## Evidence

Operator decision 2026-12-27.

## Consequences and next test

Each strategy gets its own policy file, sleeve of the account and pre-flight. Not built yet: the rewrite is planned and approved at the plan gate first. `docs/TECHNICAL_INVESTMENT_DOCUMENT.tex` still describes the old multi-factor strategy and is rewritten with it.
