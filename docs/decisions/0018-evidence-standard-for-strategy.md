# 0018 — Evidence standard for strategy

| Field | Value |
|---|---|
| Type | Standing rule |
| Area | strategy |
| Date | 2026-12-27 |
| Status | Active |

## What

We run the best strategy we can build that the evidence supports. Every strategy, and every change to one, is tested against the honest null (the benchmark, equal weight, or the same exposure without the idea), passes pre-flight, and is reproduced before it is adopted. The record states the result truthfully, including when it is weak.

## Why

The operator wants a rigorous approach to everything, and the best strategy the evidence supports.

## Evidence

`scripts/preflight_backtest.py`; `~/.claude/CLAUDE.md` first principles.

## Consequences and next test

A strategy record without its null and its pre-flight is not adoptable. Operator, 2026-12-27: every strategy is tested as it arises; none is ruled out untested, and none is adopted untested. Ideas already tested and rejected
(0011) stay rejected on that evidence; a new variant of one is a new test.
