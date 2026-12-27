# 0022 — Rebuild mainstream in the new year

| Field | Value |
|---|---|
| Type | Decision |
| Area | strategy |
| Date | 2026-12-27 |
| Status | Active |
| Note | Refines 0017 (rewrite in place, multi-strategy) |

## What

The rewrite (0017) happens in January 2027 and aims at mainstream strategies: widely used,
well-documented approaches chosen on evidence (0018), not novel signals. The strategies
run to date (factor screens, rotation, timing, the 50 IWMO / 50 IWQU tilt) were a way of
learning how the system and the market data work; they do not bind the new choice.

The October 2026 forward-picks test is dropped without scoring.

The operator declined to check the W-8BEN status in IBKR (stated: not a US person). This
closes the W-8BEN open item in 0009.

## Why

The operator wants a simple strategy to embellish and tighten over time, run from a
webapp that executes trades, with room for more than one strategy.

## Evidence

Operator decision 2026-12-27. The order path that carries over is commit `d77d2fb`.

## Consequences and next test

- 0013 (50 IWMO / 50 IWQU) stays the policy in force until the rebuild picks a strategy.
- Candidate strategies are tested against their null with pre-flight before adoption.
- Risk noted to the operator, unverified against IBKR's rules: without a valid W-8BEN on
  file a US broker may apply 24% backup withholding to sale proceeds and 30% to
  dividends. That risk falls on the planned sale of the US-listed ETFs.
