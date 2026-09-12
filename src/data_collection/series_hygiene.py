"""Price-series hygiene: flag tickers whose history is not a tradeable fund.

Ticker-level screens (``etf_filters``) cannot see a fund that has died. The
price history can. Three things reached the live universe undetected until
2026-09-12 and this module exists to stop each of them:

- **stub**: a delisted fund whose cached prints decayed to pennies. RSPI went
  from $780 to $0.0003; momentum then ranked its noise in the top 30.
- **frozen**: a fund whose price stopped moving (ERUS and RSX, Russia, 2022).
- **noise**: a series with more large single-day moves than any real broad or
  sector ETF has (RSPI had 699 days over 15%; a real fund has a handful in
  March 2020 and April 2025).
- **split**: a single unadjusted share split. The live matrix comes from FMP
  ``historical-price-eod/full``, which is raw, so on 2026-04-17 VGT shows
  -87.3% and VUG -83.1% — forward splits, never adjusted. One observation, so
  the count-based noise screen is blind to it. These funds are flagged and
  dropped, but the real remedy is to rebuild the panel from the adjusted
  endpoint; excluding the entire large-cap growth complex is a stopgap, not a
  fix.

Applied in the live scoring path (``pipeline.score_factors``) and in the
backtest diagnostic (``multi_regime_diagnostic._load_prices``) so the two see
the same universe.
"""

from __future__ import annotations

import pandas as pd

from src.utils.logging_config import get_logger

logger = get_logger(__name__)

# A real broad or sector ETF has a handful of |return| > 25% days at most
# (March 2020, April 2025). More than this is a broken series.
NOISE_MAX_DAYS: int = 5
NOISE_ABS_RETURN: float = 0.25
# Last close below this fraction of the series' maximum is a decayed stub.
STUB_FRACTION: float = 0.02
# Fewer distinct closes than this over the trailing window means the series
# has stopped printing real prices.
FROZEN_WINDOW: int = 60
FROZEN_MAX_UNIQUE: int = 2
# Live only: a fund with no print for this many rows before the end of the
# panel is delisted. The backtest must NOT apply this — it sees the whole
# history at once and would remove the fund from the years it was alive.
STALE_ROWS: int = 30
# An unadjusted share split. No real fund moves this far in one session — the
# worst honest day in the panel is about -20% (March 2020) — so a jump past
# this is the price series, not the market.
#
# Found 2026-09-12: the live matrix is built from FMP
# ``historical-price-eod/full``, which is RAW. On 2026-04-17 it shows VGT at
# -87.3%, VUG -83.1%, MGK -79.7%, IWF -74.6%, VO -74.7% and HDV -80.0%, all
# forward splits that were never adjusted, and on 2026-07-20 the whole BNY
# Mellon family at -67%. VGT's true twelve-month return is +22.2%; the panel
# reported -84.5%, which put it in the 0.6th percentile of momentum. The
# large-cap growth complex was being ranked worst-in-universe by arithmetic.
#
# This is flagged rather than silently dropped because the remedy is to fix the
# panel, not to exclude the funds.
SPLIT_ABS_RETURN: float = 0.50


def flag_unhealthy_series(prices: pd.DataFrame, drop_stale: bool = False) -> dict[str, str]:
    """Return ``{ticker: reason}`` for every column that fails a hygiene check.

    Args:
        prices: closes, dates as index, tickers as columns. NaN before a
            fund's inception and after its delisting is expected and is not
            itself a flag; the checks look at the prints that exist.
        drop_stale: also flag columns with no print in the last
            ``STALE_ROWS`` rows. True in the live scoring path (the panel
            ends today, so no recent print means delisted); False for a
            point-in-time backtest.

    Returns:
        Mapping of flagged ticker to a comma-separated reason string. Empty
        if every column is healthy.
    """
    flags: dict[str, str] = {}
    if prices.empty:
        return flags

    rets = prices.pct_change()
    noise_days = (rets.abs() > NOISE_ABS_RETURN).sum()
    last = prices.ffill().iloc[-1]
    peak = prices.max()
    n_rows = len(prices.index)

    for t in prices.columns:
        s = prices[t].dropna()
        if s.empty:
            continue
        reasons: list[str] = []
        if drop_stale:
            rows_since = n_rows - 1 - prices.index.get_loc(s.index[-1])
            if rows_since > STALE_ROWS:
                reasons.append(f"stale(no print for {rows_since} rows)")
        if noise_days[t] > NOISE_MAX_DAYS:
            reasons.append(f"noise({int(noise_days[t])} days |ret|>{NOISE_ABS_RETURN:.0%})")
        # One impossible day is a split, not noise, so the count-based noise
        # screen above cannot see it: a split is a single observation.
        split_days = rets[t].abs() > SPLIT_ABS_RETURN
        if bool(split_days.any()):
            when = rets[t].abs().idxmax()
            reasons.append(
                f"split(unadjusted {rets[t][when]:+.0%} on "
                f"{pd.Timestamp(when).date()})"
            )
        if pd.notna(last[t]) and pd.notna(peak[t]) and peak[t] > 0 and last[t] < STUB_FRACTION * peak[t]:
            reasons.append(f"stub(last {last[t]:.4g} vs peak {peak[t]:.4g})")
        if s.tail(FROZEN_WINDOW).nunique() <= FROZEN_MAX_UNIQUE and len(s) >= FROZEN_WINDOW:
            reasons.append(f"frozen({FROZEN_WINDOW}d)")
        if reasons:
            flags[t] = ", ".join(reasons)

    if flags:
        logger.warning(
            "series hygiene: %d of %d tickers flagged — %s",
            len(flags), prices.shape[1],
            "; ".join(f"{k}: {v}" for k, v in sorted(flags.items())),
        )
    return flags


def restrict_to_trading_days(
    prices: pd.DataFrame, reference: str = "SPY",
) -> tuple[pd.DataFrame, int]:
    """Drop index rows that are not real trading days.

    A wide panel built by unioning many funds' histories picks up dates that
    are not market days at all: a handful of thinly-traded or foreign-listed
    products print on US holidays and even weekends, and the union keeps those
    rows. Every such row is NaN for ~99.9% of funds, and because
    ``pct_change`` spans it, each one destroys TWO return observations for
    every fund.

    Found 2026-09-12 in the 1,892-fund panel: six Sunday rows inside a single
    60-day window (2020-07-05, 07-12, 07-26, 08-02, 08-09, 08-23) cut the
    median usable observation count from 59 to 47, which pushed every fund
    below the factor minimum and made the volatility factor return all-NaN.
    Filtering on the reference fund restores it to 59 of 59.

    Args:
        prices: wide price frame, dates as index.
        reference: a liquid fund whose print defines a market day. Must be a
            column of ``prices``.

    Returns:
        ``(filtered prices, number of rows dropped)``.

    Raises:
        KeyError: if ``reference`` is not a column.
    """
    if reference not in prices.columns:
        raise KeyError(
            f"trading-day reference {reference!r} not in the panel; "
            f"cannot establish a market calendar"
        )
    keep = prices[reference].notna()
    dropped = int((~keep).sum())
    if dropped:
        logger.warning(
            "trading-day filter: dropped %d of %d rows with no %s print "
            "(non-market days that leaked in via the union index)",
            dropped, len(prices), reference,
        )
    return prices.loc[keep], dropped


def drop_unhealthy_series(
    prices: pd.DataFrame, drop_stale: bool = False,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Convenience: return ``(prices without flagged columns, flags)``."""
    flags = flag_unhealthy_series(prices, drop_stale=drop_stale)
    if not flags:
        return prices, flags
    return prices.drop(columns=list(flags)), flags
