# 0023 — Mainstream means factor long-only ETFs

| Field | Value |
|---|---|
| Type | Decision |
| Area | strategy |
| Date | 2026-12-27 |
| Status | Active |
| Note | Defines "mainstream" in 0022 |

## What

The January rebuild's base strategy is a factor-based, long-only equity strategy held in
Irish UCITS factor ETFs and benchmarked against ACWD. Stage 1 of the rebuild tests factor
candidates only: single-factor funds, fixed factor mixes, and a multi-factor fund, each
against ACWD and MSCI World (IWDA) with pre-flight (0018).

## Why

The operator wants a mainstream base that can later be extended (0024, 0025).

## Evidence

Prior results to build on, 2015-11 to 2026-12, pre-flight passed
(~/trade_data/SmartBeta/research/2026-12-27_panel/factor_run1.txt, followup_run1.txt):

| Candidate | CAGR % | vs ACWD pp/yr |
|---|---|---|
| ACWD (benchmark) | 10.94 | 0.00 |
| 50/50 momentum / quality (IWMO / IWQU) | 11.87 | +0.93 |
| Value (IWVL) | 10.32 | -0.61 |
| Multi-factor fund (IFSW) | 10.17 | -0.76 |
| Min-vol (MVOL) | 7.80 | -3.13 |
| Size, mid-cap equal weight (IWSZ) | 7.73 | -3.21 |

Momentum and quality are the only factors that beat ACWD over the full window. IWMO alone
(+1.56pp), IWQU alone (+0.13pp), IWDA (+0.48pp) and the blends B1 (+0.49pp) and M2 (+0.54pp)
also beat it (factor_run1.txt, followup_run1.txt). The 50/50 mix was the best of the mixes
tried (0013), but its edge is not proven: bootstrap P(active <= 0) is 22% against ACWD, and
after 2020 the mix leads by only +0.32pp a year. Stage 1 re-tests it fresh rather than
assuming it.

## Consequences and next test

0013 stays in force until stage 1 reports.
