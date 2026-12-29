# 0013 — Strategy 50 iwmo 50 iwqu

| Field | Value |
|---|---|
| Type | Decision |
| Area | strategy |
| Date | 2026-12-27 |
| Status | SUPERSEDED by 0031 |
| Note | Supersedes 0012 |

## What

Strategy: 50% IWMO (iShares MSCI World Momentum, IE00BP3QZ825) / 50% IWQU (iShares MSCI World Quality, IE00BP3QZ601), LSE USD lines, benchmark ACWD (IE00B44Z5B48). Drift band 5 points.

## Why

Backtest 2015-11 to 2026-12: 11.87% CAGR against ACWD 10.94% (+0.93pp/yr) and IWDA 11.42% (+0.45pp/yr). Bootstrap P(active <= 0): 22% against ACWD, 34% against MSCI World. It trails World since 2020 (post-2020 window: +0.32pp/yr over ACWD, -0.44pp/yr against IWDA). It was the best of the mixes tested, so the backtest edge is biased upward by that selection. AQR 1990-2026: momentum t 3.4, quality t 3.8. The edge is a bet with long-run support, not a proven premium in these funds.

## Evidence

`configs/etf_smart_beta.toml`; ~/trade_data/SmartBeta/research/2026-12-27_panel/factor_followup.py, followup_run1.txt, aqr_factor_select.py, aqr_run1.txt, preflight_factor.txt (pre-flight passed, reproduced identically). The 12 shock days the gate lists are all real market days: 2015-08-24 (China devaluation sell-off), 2016-06-24 (Brexit vote), eight days from 2020-03-09 to 2020-05-18 (COVID crash and rebound), 2025-04-04 and 2025-04-10 (US tariff shock and pause).

## Consequences and next test

Open question 0019 tracks whether the edge is real.
