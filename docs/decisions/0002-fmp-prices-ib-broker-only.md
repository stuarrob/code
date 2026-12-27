# 0002 — Fmp prices ib broker only

| Field | Value |
|---|---|
| Type | Decision |
| Area | data |
| Date | 2026-09-15 |
| Status | Active |

## What

Prices come from FMP only, dividend-adjusted (total return). Interactive Brokers is the account and the broker, never a price source.

## Why

The old cache spliced raw prices onto adjusted ones, and a benchmark was quoted from a different basis than the strategy (2026-09-12).

## Evidence

`src/data_collection/fmp_prices.py`; CLAUDE.md safety rule 5.

## Consequences and next test

Strategy and benchmark always come off the same panel.
