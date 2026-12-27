# 0001 — Git holds source text only

| Field | Value |
|---|---|
| Type | Standing rule |
| Area | process |
| Date | 2026-09-14 |
| Status | Active |

## What

Git holds source text only: code, tests, config, `.tex` and `.md`. Data, figures, notebooks, caches and run output stay out. The compiled strategy PDFs in `docs/` are the one binary exception.

## Why

Binaries and run output in git made the repo look busier than the results justified and hid what was source.

## Evidence

CLAUDE.md "Text only"; enforced by `scripts/audit_claims.py` check E.

## Consequences and next test

Research behind a quoted number lives in `~/trade_data/ETFTrader/research/` and is never deleted.
