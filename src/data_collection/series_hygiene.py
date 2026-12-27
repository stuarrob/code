"""Calendar hygiene for the price panel: keep only the reference fund's trading days.

The per-series health screens (stub, frozen, noise, split) that lived here
served the scored ETF universe and were removed with it on 2026-12-27; the
strategy now holds a few named funds, and ``pipeline.collect_prices`` halts on
any bad series instead of dropping it. Last held in ``ca9e932``.
"""

from __future__ import annotations

import pandas as pd

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def restrict_to_trading_days(
    prices: pd.DataFrame, reference: str,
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
        reference: the fund whose print defines a market day (the policy
            benchmark). Must be a column of ``prices``.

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
