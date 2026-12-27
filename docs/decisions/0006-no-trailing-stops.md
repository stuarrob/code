# 0006 — No trailing stops

| Field | Value |
|---|---|
| Type | Decision |
| Area | risk |
| Date | 2026-09-15 |
| Status | Active |
| Note | Re-tested 2026-12-27 |

## What

No trailing stops. Existing stops are cancelled before the sale they would exceed, and none is attached to a buy.

## Why

Stops failed every arm of the 2026-12-27 re-test on the new strategies.

## Evidence

`configs/etf_smart_beta.toml` `[risk] trailing_stop_pct = 0.0`; ~/trade_data/SmartBeta/research/2026-12-27_panel/.

## Consequences and next test

Stops return only if they pass a re-test on the strategy in force.
