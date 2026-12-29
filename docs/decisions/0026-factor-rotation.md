# 0026 — Factor rotation

| Field | Value |
|---|---|
| Type | Idea |
| Area | strategy |
| Date | 2026-12-27 |
| Status | Open |
| Note | Re-opens for testing what 0011 rejected in one form (C1); nine weighting rules tested in 0032, none adopted |

## What

Rotate between factor ETFs (shift weight toward the factors expected to do best) on top
of the long-only factor base (0023).

## Why

Operator, 2026-12-27: "we're going to test all strategies as they arise." Every
candidate is tested; evidence decides (0018).

## Evidence

The one form tested so far failed: C1, momentum top-3 of 9 factor funds plus a cash
filter, returned 7.31% CAGR against ACWD 10.94% (2015-11 to 2026-12), 6.03% against
10.06% before 2020 (~/trade_data/SmartBeta/research/2026-12-27_panel/factor_run1.txt,
record 0011). Factor timing is the classic whipsaw risk, which is why the bar below requires
it to beat the static mix net of costs.

## Consequences and next test

A rotation design is adoptable only if it beats, net of costs: the static factor mix
it rotates around, ACWD, and C1. It must use a design fixed before the test (no tuning on
the full window), report turnover and the number of switches, and hold up in both the
pre- and post-2020 halves.
