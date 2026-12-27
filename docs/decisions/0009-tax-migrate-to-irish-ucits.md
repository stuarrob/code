# 0009 — Tax migrate to irish ucits

| Field | Value |
|---|---|
| Type | Decision |
| Area | tax |
| Date | 2026-12-27 |
| Status | Active |

## What

The operator is not a US person. US-listed ETFs are migrated to Irish UCITS: 15% US withholding inside the fund instead of 30% on the operator, and no US-situs estate exposure (non-residents are taxed above $60k).

## Why

About $181k of US-listed ETFs sat in the account.

## Evidence

~/trade_data/SmartBeta/research/2026-12-27_panel/tax_plan.md, ucits_tax_verification.md.

## Consequences and next test

Open items: any other citizenship or domicile. W-8BEN status is closed by 0022: the
operator declined to check it.
