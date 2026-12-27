# 0024 — Long-short factor extension

| Field | Value |
|---|---|
| Type | Idea |
| Area | strategy |
| Date | 2026-12-27 |
| Status | Open |

## What

Extend the factor strategy to long-short: long the favoured factor exposure, short the
market or the unfavoured exposure, in its own sleeve.

## Why

The operator's stated roadmap after the long-only base (0023).

## Evidence

None yet. AQR long-short factor returns 1990-2026 (momentum t 3.4, quality t 3.8, BAB t
5.5) are gross of costs and not available through long-only UCITS funds
(~/trade_data/SmartBeta/research/2026-12-27_panel/aqr_run1.txt).

## Consequences and next test

Needs, before any build: a record replacing the long-only rule (0004, CLAUDE.md safety
rule 8) with short targets, buy-stops on shorts and margin limits; the lifting of the
leverage clause of 0008; an instrument set (shorting UCITS ETFs or futures through IB,
with borrow cost); and a backtest net of borrow and financing against its null.
