# Parked ideas — removed 2026-12-27

Two unproven ideas were deleted from the repo on 2026-12-27 (operator decision): neither comes
back until a base long-only strategy is running. This page is the record a revisit starts from.
Nothing here is evidence that either idea works.

- **Code:** last commit holding both is `618f941`; the FX notebooks went earlier, in `d4feb63`
  (see `d4feb63^:signals/...`). Restore with `git checkout 618f941 -- <path>`.
- **Data and copies (outside git, the only provenance — keep):**
  `~/trade_data/ETFTrader/research/2026-09-15_removed_from_repo/` and
  `~/trade_data/ETFTrader/{fx_options,fx_options_db,fx_sabr,fx_spot,leveraged}`.

| Idea | Verdict | Tests | Order code |
|---|---|---|---|
| A. FX skew divergence | Unproven: in-sample, look-ahead in thresholds, never pre-flighted | none | **unsafe — never reuse** |
| B. Leveraged ETF momentum sleeve | Headline not reproducible from any code found; never pre-flighted | none | duplicate-order hazard |

## A. FX skew divergence

### Idea
Short-dated skew leads longer-dated skew. Fit SABR to CME FX futures options. When the fast
tenor's rho has moved and the slow tenor's rho is still quiet, trade in the direction the fast
tenor implies.

### Rules (`signals/scripts/fx_skew_divergence.py`, `PAIR_CONFIGS`)

| Pair | Fast / slow | Fast metric | Fast quantile | Slow metric | Quiet quantile | Direction | Hold (days) | Volume filter |
|---|---|---|---|---|---|---|---|---|
| EURUSD | 1W / 1M | 3d change | top 25% | deviation from 10d mean | below 0.50 | bull | 5 | put/call z < 0 |
| GBPUSD | 1M / 1W | 5d change | top 20% | deviation from 5d mean | below 0.40 | bull | 7 | put/call z < 0.5 |
| USDJPY | 1M / 3M | 7d change | bottom 25% | 3d change | below 0.50 | bear (rho falls, USDJPY rises) | 10 | total volume z < 0.5 |

- "Quiet" means the absolute slow metric is below that quantile of its own history.
- Slices with |rho| > 0.98 are dropped. Per date and tenor, the expiry nearest the target DTE is kept.
- Volume z-scores use an expanding window (minimum 20 days).
- **SABR:** lognormal (beta = 1) Hagan formula; alpha, rho, nu by L-BFGS-B; spot or underlying
  used as forward (`src/fx_options/sabr.py`). IVs from Black-76 with r = 0 (`black76.py`).
- **Quality score:** 0.30 fast-move percentile + 0.20 slow-quiet + 0.15 alpha + 0.15 (1 − |rho|/0.98)
  + 0.20 nu. Above 0.60 strong, above 0.40 medium, else weak (3, 2, 1 contracts).
- **Sizing:** $5,000 budget; assumed margin per contract EUR 1,200, GBP 1,000, JPY 800.
- **Instrument:** about 30-day 25-delta risk reversal on CME FX futures options.
- `src/fx_options/signals.py` was a separate, wider SABR feature builder; the traded signal did not use it.

### Data

| Data | Source | Collector |
|---|---|---|
| Option history (GLBX.MDP3 daily settles, definitions, futures) | Databento, paid, `DATABENTO_API_KEY` | `databento_fx_collector.py` |
| Live option snapshots (mid, Greeks) | IB `reqMktData` | `fx_option_collector.py` |
| Daily spot midpoints | IB `IDEALPRO` | `fx_spot_collector.py` |

Window: 2023-02-20 to 2026-02-19, about three years.

### Evidence (stored notebook output, `fx_skew_divergence.ipynb`, "HONEST ASSESSMENT") — not pre-flighted

| Pair | t | Hit | Mean (bps) | n | Sharpe | Return | Max DD |
|---|---|---|---|---|---|---|---|
| EURUSD | +3.01 | 78% | +66 | 23 | 1.98 | 18.8% | −1.4% |
| GBPUSD | +3.41 | 75% | +55 | 24 | 1.74 | 14.8% | −1.5% |
| USDJPY | +4.84 | 80% | +120 | 35 | 1.17 | 18.6% | −4.3% |

Defects the notebook itself lists: 12 tests with Bonferroni p < 0.0042 leave 2 of 12 surviving;
GBP was discovered in-sample; EUR and JPY tenor pairs were selected from a scan; direction
filtering is in-sample; small samples; look-ahead in the quantile thresholds (still in the code).

Further: two bugs were fixed to reach these figures (a JPY sign error; trading both directions —
EUR bull-only moved Sharpe from 0.17 to 1.98). The table's GBP pair is 1M vs 3M but the code
trades 1M vs 1W; `02_strategy_analysis.ipynb` gives lower figures (Sharpe EUR 1.94, GBP 1.25,
JPY 1.06; GBP n = 19). Option results (`fx_skew_option_strategies.ipynb`) assume 10x leverage
(spot CAGR 5.5% / Sharpe 3.39; ATM option 15.0% / 2.15; risk reversal 20.3% / 3.53), are priced
off the fitted SABR surface, and show no bid/ask cost. No random-entry or other null was found.

### What was built

| Files | Lines | State |
|---|---|---|
| `src/fx_options/` | 757 | Pricing and calibration ran |
| Three collectors | 1,618 | Data on disk |
| `signals/scripts/` | 1,133 | Signal ran; execution unsafe |
| `notebooks/scripts/s8`–`s10` | 387 | `s10` broken: passes `beta=` to `calibrate_surface`, which has no such argument |
| `daily_fx_surface.py`, `ib_wait.py` | 331 | Collect and fit |

The signal read `fx_sabr/sabr_params_historical.parquet`, which no tracked script writes (the daily
job writes `sabr_params.parquet`), so new data never reached the signal. Closing expired positions
was a `TODO`. Databento CHF options mapped to `OZS.OPT`, which looks like the soybean root (unverified).

### Orders and safety (`fx_signal_execute.py`) — never reuse
Two separate GTC limit orders per risk reversal, `confirm=False` (dry run) by default, port 4001 (live).
**Both legs were `LimitOrder(..., 0)`:** a buy at 0 won't fill, a sell at 0 is marketable at any bid —
the likely result is a naked short option. The legs were not a combo, so one could fill alone. It
first cancelled open EUR, GBP and JPY orders. `Future(symbol, exchange="CME")` with no month may not qualify.

### A revisit needs, in order
1. Walk-forward thresholds and pair selection, with no look-ahead.
2. Test on data after 2026-02-19 (genuinely out of sample).
3. A null: random entry dates with the same direction and hold.
4. Real bid/ask pricing.
5. New execution as a priced combo order with a working exit.

## B. Leveraged ETF momentum sleeve

### Idea (`docs/LEVERAGED_STRATEGY_DOCUMENT.tex` v4.0, 2026-07-11)
- **Holdings:** TECL (3x technology), ROM (2x technology), NAIL (3x homebuilders), a third each.
- **Trend gate:** reference (XLK for TECL and ROM, ITB for NAIL) above its 200-day SMA.
- **Volatility gate:** 20-day annualised realised vol of the reference below 22%.
- **VVIX overlay** (Friday close): below 100 → 100% exposure; 100–160 → 50%; 160+ → 0%.
- **Cash:** SGOV when out. **Timing:** signal Friday close, trade Monday.
- **Rebalance:** on state change, first Friday of the month, or any leg drifting > 5pp.
- **Sizing:** 10% of NAV (under quarter-Kelly); 5% if the core is risk-off; freeze above 25% drawdown until below 15%.
- **Cost assumed:** 5 bps per trade.
- **Operating design (`ADR-0002`, Proposed, never built):** separate Streamlit app; 2 months
  paper, 3 months manual live, then semi-auto; alerts; quarterly recalibration; $1,000 cash
  reserve and a cash cap on buys.

### Data
IB daily parquet in `~/trade_data/ETFTrader/ib_historical/` — later found unadjusted (no
dividends) with split artifacts, and no longer refreshed. VIX from yfinance; VVIX from CBOE.

### Evidence as stated in the document — not pre-flighted, not reproducible

| Item | CAGR | Sharpe | Max DD |
|---|---|---|---|
| Recommended stack, 2015-08 to 2026-07, net | 30.7% | 1.34 | −26.7% |
| Same without the VVIX overlay | 34.7% | 1.25 | −36.4% |
| TECL alone (gates only, 16.5y) | 32.2% | 0.87 | −45.5% |
| ROM alone | 23.1% | 0.84 | −32.8% |
| NAIL alone (10.9y) | 16.7% | 0.57 | −54.1% |
| "Post-2020" equal-weight top 3 | 29.4% | 1.34 | −18.3% |

Walk-forward out-of-sample Sharpe, fixed 22% vol gate vs re-fitted: TECL 0.94 / 0.76, NAIL 0.58 /
0.52, ROM 0.93 / 0.68. Stress correlation with SPY 0.20 vs 0.92 buy-and-hold.

Known problems: **no code exists** for the VVIX overlay, SGOV routing or the three-fund portfolio;
tickers and overlay thresholds were chosen on the reported window (15 overlay designs compared),
so "post-2020" is not out of sample; no null (same funds, same average exposure, no timing); SGOV
said to add ~2pp but the overlay table shows 34.7% with and without it; costs stated as 22 bps/yr
in one place and ~60 bps/yr in another; Sharpe and vol differ between the tex and the ADR.

A later four-agent tournament (Sept 2026, memory note only) reported "TREND-R4" at 25.5% vs 24.0%
for an average-weight null, worst fall −21.4% vs −39.4%, Sharpe 1.16 vs 0.97 — in-sample, never
validated, and the script it cites (`strat_trend_r4.py`) is not in the repo or its history. Treat
those numbers as uncheckable.

### What was built

| Files | Lines | What it actually did |
|---|---|---|
| `src/leveraged/` | 1,150 | Single-fund backtest, configs A–G: SMA, vol filter at **20%**, vol sizing, ratchet, VIX blend or exit; trades at the same Friday close as the signal (look-ahead) |
| `s11_leveraged.py` | 146 | Ran the grid |
| `s12_leveraged_execute.py` | 789 | **TECL + NAIL 50/50**, SMA + 22% vol, $30,000 budget — no ROM, VVIX or SGOV |

### Orders and safety (`s12`)
GTC limits 1% through the reference price; `confirm=False` default; port 4001 (live). Orders placed
with client id 18 and checked with id 17 without `reqAllOpenOrders()`, so working orders could look
"missing" and be resubmitted. No cash cap on buys, no data-freshness check.

### A revisit needs, in order
1. Rebuild the documented rules in code on total-return data, trading the day after the signal.
2. Pre-flight.
3. Nulls: buy-and-hold and constant exposure in the same funds; shuffled timing.
4. Hold out data after 2026-07.
5. Only then new execution code with the cash cap and order-visibility protections — and check
   UCITS/tax eligibility first: these are US-listed leveraged ETFs.
