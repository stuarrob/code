"""The strategy: fixed target weights and the drift check that decides a rebalance.

There is no scoring and no optimiser. The policy names the funds and their
weights; this module turns them into a target and says whether the account has
drifted far enough from it to trade. ``proposal.propose_trades`` then builds the
orders.

A rebalance is due when any of these holds:
  - the account holds a long position in a fund outside the target set (for
    example the US-listed ETFs being migrated to UCITS);
  - the account holds none of the target funds;
  - any target fund's share of the strategy book is more than
    ``policy.drift_threshold`` (absolute) from its target.

The strategy book is the market value of the target funds alone, so idle cash
and positions outside the strategy do not count as drift.

A cash sleeve named in the policy is neither drift nor off-target, and
:func:`strategy_snapshot` removes it (and any order on it) before a proposal is
built, so a rebalance never sells it and never sizes the strategy against it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from src.portfolio.ib_state import (
    IBSnapshot, assert_no_working_orders, assert_tradable_positions,
)
from src.portfolio.policy import SmartBetaPolicy


@dataclass(frozen=True)
class DriftCheck:
    """Where the account stands against the target.

    Attributes:
        target: target weight per strategy ticker; sums to 1.0.
        current: each target fund's share of the strategy book (0 if not held,
            all zeros if no target fund is held).
        drift: current - target, per ticker (signed; fraction, not points).
        max_abs_drift: largest absolute drift.
        off_target: tickers held long that are not in the target set, sorted.
        needs_rebalance: True if any rebalance condition holds.
        reasons: one plain-language line per condition that holds.
    """

    target: pd.Series
    current: pd.Series
    drift: pd.Series
    max_abs_drift: float
    off_target: tuple[str, ...]
    needs_rebalance: bool
    reasons: tuple[str, ...]


def target_weights(policy: SmartBetaPolicy) -> pd.Series:
    """Target weights indexed by IB ticker, in policy order; sums to 1.0."""
    return pd.Series({h.fund.ticker: h.weight for h in policy.holdings}, dtype=float)


def check_drift(snapshot: IBSnapshot, policy: SmartBetaPolicy) -> DriftCheck:
    """Compare the account with the target and decide whether to rebalance.

    Args:
        snapshot: read-only IB account snapshot; long positions only are read
            (shorts are covered by the proposal regardless).
        policy: the strategy policy.

    Returns:
        :class:`DriftCheck`.
    """
    target = target_weights(policy)
    longs = {p.ticker: float(p.market_value) for p in snapshot.long_positions}
    held = pd.Series({t: longs.get(t, 0.0) for t in target.index}, dtype=float)
    book = float(held.sum())
    current = held / book if book > 0 else held * 0.0
    drift = current - target
    max_abs = float(drift.abs().max())
    sleeve = policy.cash_sleeve.ticker if policy.cash_sleeve is not None else None
    off_target = tuple(sorted(t for t in longs if t not in target.index and t != sleeve))

    reasons: list[str] = []
    if off_target:
        reasons.append(f"{len(off_target)} holding(s) outside the strategy to sell: "
                       f"{', '.join(off_target)}")
    if book <= 0:
        reasons.append("no target fund is held yet")
    elif max_abs > policy.drift_threshold:
        worst = drift.abs().idxmax()
        reasons.append(f"{worst} is {drift[worst]:+.1%} from target, beyond the "
                       f"{policy.drift_threshold:.0%} band")
    return DriftCheck(target=target, current=current, drift=drift, max_abs_drift=max_abs,
                      off_target=off_target, needs_rebalance=bool(reasons),
                      reasons=tuple(reasons))


def strategy_snapshot(snapshot: IBSnapshot, policy: SmartBetaPolicy) -> IBSnapshot:
    """The account as the proposal should see it: without the cash sleeve.

    Removes the sleeve's positions and open orders, and takes its market value
    off NAV and gross position value. ``propose_trades`` then sizes the
    strategy on NAV minus the sleeve and never proposes a trade in it; the
    execution path works from the proposal alone, so it never sees the sleeve
    either.

    Args:
        snapshot: read-only IB account snapshot.
        policy: the strategy policy.

    Returns:
        The same snapshot if the policy has no sleeve, else a filtered copy.

    Raises:
        UnsupportedPositionError: a position is not a USD stock or ETF.
        WorkingOrderError: an order other than a trailing stop is working.
        Both are checked here because every proposal, and every send's
        re-check of the account, starts here.
    """
    assert_tradable_positions(snapshot)
    assert_no_working_orders(snapshot)
    if policy.cash_sleeve is None:
        return snapshot
    sleeve = policy.cash_sleeve.ticker
    kept = tuple(p for p in snapshot.positions if p.ticker != sleeve)
    value = sum(float(p.market_value) for p in snapshot.positions if p.ticker == sleeve)
    return replace(
        snapshot, positions=kept,
        open_orders=tuple(o for o in snapshot.open_orders if o.ticker != sleeve),
        nav=float(snapshot.nav) - value,
        gross_position_value=float(snapshot.gross_position_value) - value,
    )
