# 0016 — Order path limit orders and guards

| Field | Value |
|---|---|
| Type | Decision |
| Area | execution |
| Date | 2026-12-27 |
| Status | Active |

## What

Every order is a DAY limit 50 bps past the reference price, rounded to the tick toward the reference. Contracts are pinned: policy funds by ISIN plus USD on LSEETF, held positions by IB contract id. Sells finish before buys, and buys go only if confirmed cash covers them. A proposal sends once, to the account it was reviewed on, and only if the account still matches it; the dry-run preview must belong to the proposal being sent. Any position that is not a USD stock or ETF, and any working order other than a trailing stop, halts both proposal and send. Retry sends only the unfilled remainder, once per send, after re-checking the account: no sale above the shares held now, no buy the cash no longer covers.

## Why

The 2026-12-27 audit found five critical order-path defects. LSE "ACWI" (sterling) and "ACWD" (USD) share one ISIN, so the ISIN alone cannot pick the line.

## Evidence

`src/portfolio/execution.py`; `proposal.LIMIT_OFFSET_BPS`; `ib_state.assert_tradable_positions`, `ib_state.assert_no_working_orders`; tests in `test_execution.py`, `test_long_only.py`, `test_app_send.py`. Reviewed by the panel 2026-12-27 (see the review log).

## Consequences and next test

No order has yet been sent through this path.
