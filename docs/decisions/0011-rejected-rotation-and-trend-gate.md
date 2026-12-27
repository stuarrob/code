# 0011 — Rejected rotation and trend gate

| Field | Value |
|---|---|
| Type | Rejected |
| Area | strategy |
| Date | 2026-12-27 |
| Status | Active |

## What

Rejected: sector rotation (S4); momentum rotation (C1, 7.31% CAGR); trend gate to cash (A1, 8.54% CAGR against ACWD 10.94%, drawdown cut from -33.6% to -23.7%).

## Why

S4 is stale after the post-COVID regime change. C1 lost to buy-and-hold. A1 buys drawdown at 2-3pp/yr of return, and return is the priority.

## Evidence

~/trade_data/SmartBeta/research/2026-12-27_panel/factor_test.py, factor_results.csv, factor_run1.txt (2015-11 to 2026-12, pre-flight passed).

## Consequences and next test

A1 is the candidate if drawdown ever becomes the priority.
