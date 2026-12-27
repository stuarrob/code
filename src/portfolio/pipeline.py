"""Price load for the strategy: the policy's funds from the FMP panel, guarded.

The applet calls :func:`collect_prices` to load the dividend-adjusted closes of
every fund the policy names (holdings and benchmark). Three guards run on load
and each halts the run, because the proposal prices new buys from this panel:

- every fund is present (``MissingFundError``);
- no fund shows an impossible one-day move, the signature of a raw, unadjusted
  panel (``RawPriceBasisError``);
- no fund, and not the panel, is stale (``StalePriceDataError``).

With a handful of named funds there is no tolerance band: one bad series is
one of the funds the account will hold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data_collection.fmp_prices import DEFAULT_PROCESSED_DIR, PANEL_FILENAME
from src.portfolio.policy import SmartBetaPolicy
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

# Freshness gate. 7 calendar days tolerates a long weekend plus a missed
# refresh; beyond that the feed has stopped.
_MAX_STALENESS_DAYS = 7
# A real equity ETF's worst honest session is about -12% (MSCI World factor
# funds, 12 March 2020). A move past 50% is an unadjusted split or a data fault,
# so the guard fires only on data that cannot be real.
_IMPOSSIBLE_DAILY_MOVE = 0.50


@dataclass(frozen=True)
class PriceLoad:
    """Outcome of :func:`collect_prices`.

    Attributes:
        prices: dates x IB tickers (policy holdings, then the benchmark),
            dividend-adjusted closes in USD, forward-filled across the
            calendar's gaps (e.g. a day one fund did not print).
        source: filename of the panel that was loaded.
        start_date: first date in the frame.
        end_date: last date in the frame.
        n_tickers: number of funds loaded.
    """

    prices: pd.DataFrame
    source: str
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    n_tickers: int


class MissingFundError(RuntimeError):
    """Raised when a fund the policy names is not in the price panel.

    Deliberately fatal: without a price the proposal cannot size a buy, and a
    missing benchmark would leave the strategy judged against nothing.
    """


class RawPriceBasisError(RuntimeError):
    """Raised when a fund's series looks raw where total-return was required.

    Deliberately fatal. Raw closes carry unadjusted splits and omit dividends.
    Both were live until 2026-09-12: VGT's true twelve-month return was +22%
    while the matrix reported -85%.
    """


class StalePriceDataError(RuntimeError):
    """Raised when the panel, or any fund in it, is too old to trade on.

    Deliberately fatal. Stale prices size orders on an old market. Before the
    guard existed (2026-09-12) the processed matrix ran 16 days behind and
    SPLG's last print in it was ten months old.
    """


def collect_prices(
    policy: SmartBetaPolicy,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    max_staleness_days: int = _MAX_STALENESS_DAYS,
) -> PriceLoad:
    """Load the policy's funds from the FMP dividend-adjusted panel.

    Args:
        policy: the strategy policy; ``policy.funds`` names the series.
        processed_dir: directory holding the panel written by
            :func:`src.data_collection.fmp_prices.refresh_prices`.
        max_staleness_days: calendar days the newest bar of any fund may lag
            today before loading is refused.

    Returns:
        :class:`PriceLoad`, columns renamed from FMP symbols to IB tickers.

    Raises:
        FileNotFoundError: if there is no panel.
        MissingFundError: if a policy fund is absent from the panel.
        RawPriceBasisError: if a fund has an impossible one-day move.
        StalePriceDataError: if the panel or any fund is stale.
    """
    path = Path(processed_dir) / PANEL_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"No price panel at {path}. Refresh prices from FMP (Step 2).")
    panel = pd.read_parquet(path)

    symbols = {f.fmp_symbol: f.ticker for f in policy.funds}
    missing = sorted(s for s in symbols if s not in panel.columns)
    if missing:
        raise MissingFundError(
            f"{path.name}: no price series for {', '.join(missing)}. Refresh prices from FMP.")
    as_printed = panel[list(symbols)].rename(columns=symbols).dropna(how="all")

    _assert_total_return_basis(as_printed, source=path.name)
    _assert_prices_fresh(as_printed, source=path.name, max_staleness_days=max_staleness_days)

    prices = as_printed.ffill()
    logger.info("Loaded %d funds from %s, %s to %s", prices.shape[1], path.name,
                prices.index.min().date(), prices.index.max().date())
    return PriceLoad(prices=prices, source=path.name, start_date=prices.index.min(),
                     end_date=prices.index.max(), n_tickers=prices.shape[1])


def _assert_total_return_basis(prices: pd.DataFrame, source: str) -> None:
    """Fail if any fund has a one-day move no real fund can have.

    Args:
        prices: dates x tickers, as printed (NaN = no print).
        source: filename, for the error message.

    Raises:
        RawPriceBasisError: on any move larger than ``_IMPOSSIBLE_DAILY_MOVE``.
    """
    moves = prices.pct_change(fill_method=None).abs()
    breached = moves.gt(_IMPOSSIBLE_DAILY_MOVE).any()
    if breached.any():
        when = {t: str(moves[t].idxmax().date()) for t in sorted(breached[breached].index)}
        raise RawPriceBasisError(
            f"{source}: one-day move over {_IMPOSSIBLE_DAILY_MOVE:.0%} in {when}. The "
            f"series is raw or faulty: rebuild it from FMP historical-price-eod/"
            f"dividend-adjusted before trading.")


def _assert_prices_fresh(prices: pd.DataFrame, source: str, max_staleness_days: int) -> None:
    """Fail if any fund's last print is more than ``max_staleness_days`` old.

    Must be given the frame as printed, before any forward-fill: a filled frame
    has no gaps, so every fund would look current.

    Args:
        prices: dates x tickers, as printed (NaN = no print).
        source: filename, for the error message.
        max_staleness_days: calendar days a last print may lag today.

    Raises:
        StalePriceDataError: if the frame is empty or any fund is stale.
    """
    if prices.empty:
        raise StalePriceDataError(f"{source}: price frame is empty")
    today = pd.Timestamp.today().normalize()
    stale: dict[str, str] = {}
    for ticker in prices.columns:
        last = prices[ticker].last_valid_index()
        if last is None:
            stale[ticker] = "never printed"
            continue
        lag = (today - pd.Timestamp(last).normalize()).days
        if lag > max_staleness_days:
            stale[ticker] = f"last print {pd.Timestamp(last).date()} ({lag}d)"
    if stale:
        raise StalePriceDataError(
            f"{source}: stale beyond {max_staleness_days} days: "
            + "; ".join(f"{t} {why}" for t, why in stale.items())
            + ". Refresh prices from FMP before trading.")
