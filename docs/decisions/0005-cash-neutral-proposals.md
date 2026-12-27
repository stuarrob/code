# 0005 — Cash neutral proposals

| Field | Value |
|---|---|
| Type | Standing rule |
| Area | risk |
| Date | 2026-07-10 |
| Status | Active |
| Note | Amended 2026-12-27 |

## What

A proposal never spends more than cash less the reserve. Since 2026-12-27 buys are budgeted at their limit price plus estimated cost, sells at their limit price less cost.

## Why

A 2026-07-10 proposal over-invested and put about 30% margin on the account.

## Evidence

`proposal.propose_trades` cash cap; `TradeProposal.cash_after_at_limits`; tests in `test_proposal.py`.

## Consequences and next test

Execution re-checks the cash against confirmed sale proceeds before any buy (0016).
