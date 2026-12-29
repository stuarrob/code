# 0014 — Ibta cash sleeve and reserve

| Field | Value |
|---|---|
| Type | Decision |
| Area | risk |
| Date | 2026-12-27 |
| Status | SUPERSEDED by 0031 |

## What

IBTA (short Treasuries, IE00BYXPSP02) is a cash sleeve a rebalance never trades, outside the strategy book, held on top of a $30k cash reserve. A planned $20k withdrawal is kept in cash.

## Why

Temporary: the operator will spend most of IBTA on the strategy once a transfer out of the account is confirmed.

## Evidence

`[cash_sleeve]` and `[risk] cash_reserve` in the policy; Step 1 "Planned withdrawal" in the app.

## Consequences and next test

Deleting `[cash_sleeve]` makes the next proposal sell IBTA into the holdings.
