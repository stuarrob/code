"""Backtest engine: target weights -> daily net returns (record 0027).

Method (fixed before any result is seen; carried over from the 2026-12-27 panel
research, ``factor_test.py``):

- A decision is taken at the close of the ``offset``-th trading day before each
  month end, using only prices up to that close. It is traded at the close of
  the next session, so that session's return is earned on the old holdings.
- Weights drift with returns between rebalances.
- Cost: ``cost_bps`` per unit of weight traded, one way, on every column
  including cash. Cash is held as a T-bill fund (``cash`` column), so moving
  into or out of it is a trade. The opening purchase is charged on the full
  book.
- Headline returns average several offsets ("staggered tranches"), because the
  choice of decision day alone moves results materially (panel finding). The
  average of tranche returns is a book re-split equally across tranches every
  day at no cost; the research did the same. For fixed weights the effect is
  second order.

Returns are simple daily returns, as fractions. Prices are total-return
(dividend-adjusted) closes; the caller states the basis.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.backtesting.strategies import Strategy
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

# A fund that misses a print on a calendar day carries its last close for at
# most this many sessions; a longer gap is a data defect and stays NaN.
MAX_FFILL_SESSIONS = 5
_WEIGHT_TOL = 1e-9


class BacktestDataError(ValueError):
    """The price data cannot support the backtest (missing or broken series)."""


def prepare_prices(panel: pd.DataFrame, calendar: str) -> pd.DataFrame:
    """Put a price panel on one market calendar.

    Args:
        panel: dates x funds, total-return closes.
        calendar: column whose non-missing dates define a market day (the
            benchmark).

    Returns:
        Prices on the calendar's days, each gap of up to
        :data:`MAX_FFILL_SESSIONS` filled with the last close. Leading NaNs
        (before a fund's first print) stay NaN.

    Raises:
        BacktestDataError: if ``calendar`` is not in the panel.
    """
    if calendar not in panel.columns:
        raise BacktestDataError(f"calendar fund {calendar!r} is not in the panel")
    days = panel.index[panel[calendar].notna()]
    return panel.reindex(days).ffill(limit=MAX_FFILL_SESSIONS)


def risk_free_returns(prices: pd.DataFrame, column: str, start: pd.Timestamp) -> pd.Series:
    """Daily returns of the risk-free fund from ``start``.

    A gap of up to :data:`MAX_FFILL_SESSIONS` was already forward-filled by
    :func:`prepare_prices`: it reads as zero returns, then the missed accrual
    on the day prices resume. Longer gaps stay NaN and raise here.

    Raises:
        BacktestDataError: if any day in the window has no return. A gap would
            otherwise be read as a zero rate and bias every Sharpe ratio.
    """
    rf = prices[column].pct_change(fill_method=None).loc[start:]
    gaps = rf.index[rf.isna()]
    if len(gaps):
        raise BacktestDataError(
            f"risk-free {column}: no return on {len(gaps)} days from {gaps[0].date()}")
    return rf


def decision_dates(calendar: pd.DatetimeIndex, offset: int) -> pd.DatetimeIndex:
    """The ``offset``-th trading day before each month end (0 = last day).

    A month with fewer than ``offset + 1`` trading days uses its first day. The
    last month of the calendar may be incomplete, and its last day is then
    treated as month end. That is harmless for fixed weights; fix it before a
    signal strategy is tested.
    """
    groups = pd.Series(calendar, index=calendar).groupby(calendar.to_period("M"))
    picks = [g.iloc[-1 - offset] if len(g) > offset else g.iloc[0] for _, g in groups]
    return pd.DatetimeIndex(picks).sort_values()


def target_schedule(strategy: Strategy, prices: pd.DataFrame,
                    dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Call the strategy at each decision date with the prices known then.

    Returns:
        Decision dates x funds, weights; funds a strategy omits are 0.

    Raises:
        BacktestDataError: if a weight is negative or the weights sum above 1.
    """
    rows = {d: strategy(d, prices.loc[:d]) for d in dates}
    weights = pd.DataFrame(rows).T.fillna(0.0)
    if (weights.to_numpy() < -_WEIGHT_TOL).any():
        raise BacktestDataError("a strategy returned a negative weight; the book is long-only")
    if (weights.sum(axis=1) > 1 + _WEIGHT_TOL).any():
        raise BacktestDataError("a strategy's weights sum above 1; there is no leverage")
    return weights


def simulate(weights: pd.DataFrame, returns: pd.DataFrame, start: pd.Timestamp,
             cost_bps: float, cash: str) -> pd.Series:
    """Run one weight schedule through the returns.

    Args:
        weights: decision dates x funds, from :func:`target_schedule`. The
            remainder of each row is put in ``cash``.
        returns: dates x funds, simple daily returns on the market calendar.
        start: first day of the test window; the book is bought at its close
            from the last decision on or before the previous session.
        cost_bps: one-way cost per unit of weight traded, basis points.
        cash: column holding uninvested weight (a T-bill fund).

    Returns:
        Daily net returns from ``start``; the first value is minus the
        opening cost.

    Raises:
        BacktestDataError: if a held fund has no return on a day it is held.
    """
    book = weights.copy()
    book[cash] = book.get(cash, 0.0) + (1.0 - book.sum(axis=1)).clip(lower=0.0)
    cols = list(book.columns)
    missing = [c for c in cols if c not in returns.columns]
    if missing:
        raise BacktestDataError(f"no returns for {', '.join(missing)}")
    window = returns.loc[start:, cols]
    days = window.index
    rv = window.to_numpy()
    cost = cost_bps / 1e4

    targets: dict[int, np.ndarray] = {}
    for d, row in book.iterrows():
        i = int(days.searchsorted(d, side="right"))
        if i < len(days):
            targets[i] = row.to_numpy()   # later decisions for the same session win

    held: np.ndarray | None = None
    out = np.full(len(days), np.nan)
    for k in range(len(days)):
        if held is None:
            if k in targets:
                held = targets[k].copy()
                out[k] = -np.abs(held).sum() * cost
            continue
        live = held > 0
        if np.isnan(rv[k, live]).any():
            bad = [cols[j] for j in np.flatnonzero(live) if np.isnan(rv[k, j])]
            raise BacktestDataError(f"{days[k].date()}: no return for held {', '.join(bad)}")
        grown = held * (1.0 + np.nan_to_num(rv[k]))
        out[k] = grown.sum() - 1.0
        held = grown / grown.sum()
        if k in targets:
            out[k] -= np.abs(targets[k] - held).sum() * cost
            held = targets[k].copy()
    return pd.Series(out, index=days).dropna()


def run_staggered(strategy: Strategy, prices: pd.DataFrame, start: pd.Timestamp,
                  cost_bps: float, cash: str, offsets: Sequence[int]) -> pd.Series:
    """Average :func:`simulate` over several decision-day offsets.

    Args:
        strategy: the strategy under test.
        prices: from :func:`prepare_prices`, including ``cash``.
        start: first day of the test window.
        cost_bps: one-way cost, basis points.
        cash: the cash column.
        offsets: trading days before month end at which decisions are taken.

    Returns:
        Daily net returns, the mean of the tranches on their common dates.
    """
    returns = prices.pct_change(fill_method=None)
    runs = []
    for offset in offsets:
        dates = decision_dates(prices.index, offset)
        first = dates[dates < start]
        dates = dates[dates >= first[-1]] if len(first) else dates
        runs.append(simulate(target_schedule(strategy, prices, dates), returns,
                             start, cost_bps, cash))
    common = runs[0].index
    for run in runs[1:]:
        common = common.intersection(run.index)
    return pd.concat([r.reindex(common) for r in runs], axis=1).mean(axis=1)
