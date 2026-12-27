# 0004 — Long only stops never exceed holdings

| Field | Value |
|---|---|
| Type | Standing rule |
| Area | risk |
| Date | 2026-09-15 |
| Status | Active |

## What

The account is long-only. No stop may exceed the shares held; a stop is cancelled, by the client that placed it, before the sale it would exceed. Shorts are covered to flat.

## Why

On 2026-09-15 sells had left their stops in place: 67 funds carried more stop shares than holdings and three stops had fired into shorts.

## Evidence

CLAUDE.md safety rule 8; `tests/test_portfolio/test_long_only.py`.

## Consequences and next test

Long-short is a later policy change that replaces this rule, never a bypass of it.
