# 0010 — Parked code deleted

| Field | Value |
|---|---|
| Type | Decision |
| Area | process |
| Date | 2026-12-27 |
| Status | Active |

## What

The parked FX-options, leveraged-sleeve and rules-universe code is deleted.

## Why

Correct and unused code reads as part of the system when it is not.

## Evidence

Commit `ca9e932`; `docs/PARKED_IDEAS.md` records what each did and what a revisit needs.

## Consequences and next test

They return only after a base long-only strategy is running.
