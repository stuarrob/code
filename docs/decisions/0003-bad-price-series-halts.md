# 0003 — Bad price series halts

| Field | Value |
|---|---|
| Type | Standing rule |
| Area | data |
| Date | 2026-09-15 |
| Status | Active |

## What

A missing fund, a move of more than 50% in a session, or a last print more than 7 days old halts the run. A bad series is never dropped or filled.

## Why

With two or three funds there is no tolerance: a bad series is one the account holds.

## Evidence

`pipeline.collect_prices` raises `MissingFundError`, `RawPriceBasisError`, `StalePriceDataError`; tests in `tests/test_portfolio/test_pipeline.py`.

## Consequences and next test

Do not catch these exceptions or loosen a threshold to make a run pass.
