"""Compare current portfolio to target and produce a trade blotter.

This is the deterministic bridge between:
  - `pipeline.optimize_portfolio` output (target weights) and
  - `ib_state.IBSnapshot` (current positions + cash + NAV) and
  - operator-supplied `cash_budget` (extra dollars to deploy this cycle)

into a concrete list of BUY / SELL / EXTEND trades, with turnover,
estimated costs, and factor-exposure deltas.

**No orders are placed here.** This module is pure computation; the
downstream applet step handles the guarded live-order path.

Design principles applied
-------------------------
- **Deterministic.** Same inputs → same outputs. No LLM. No random.
- **Slowly-varying.** Small drifts inside the policy's drift threshold
  are ignored — avoids whipsaw from tiny rebalances.
- **Cash-deployment mode.** When `cash_budget > 0`, drift thresholds are
  relaxed for BUY / EXTEND (we WANT to deploy new cash) but preserved
  for SELL (no forced churn).
- **Whole shares.** Integer share quantities; fractional shares are not
  supported on IB retail equity.
- **Minimum trade notional.** Trades below the minimum are dropped to
  avoid IB commission-drag on micro-orders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

try:
    from src.utils.logging_config import get_logger
    logger = get_logger(__name__)
except ModuleNotFoundError:
    import logging
    logger = logging.getLogger(__name__)

from src.portfolio.ib_state import IBSnapshot, OpenOrder, Position
from src.portfolio.policy import SmartBetaPolicy
from src.backtesting.costs import TransactionCostModel


DEFAULT_MIN_TRADE_NOTIONAL = 500.0  # USD

# Action labels used in blotter and downstream execution.
ACTION_BUY = "BUY"
ACTION_SELL = "SELL"
ACTION_EXTEND = "EXTEND"
# Buy back a short position to flat. The mandate is long-only, so a short is a
# defect to close, never a position to manage.
ACTION_COVER = "COVER"


class LongOnlyViolation(ValueError):
    """Raised when a proposal could leave the account short.

    Deliberately fatal. Added 2026-09-15 after sells left their trailing stops
    in place: 67 funds carried more stop shares than were held, and three stops
    had already fired into short positions (EWH, FAAR, IMOM).
    """


@dataclass(frozen=True)
class StopPlan:
    """Trailing-stop ledger for one ticker across a rebalance.

    Invariant (checked by :func:`validate_long_only`): stops left in place plus
    stops placed can never exceed the shares held after the trades, so no stop
    can ever sell shares the account does not own.

    Attributes:
        ticker: symbol.
        current_shares: long shares held before the trades (0 if flat or short).
        post_trade_shares: long shares held after the trades.
        existing_stops: open TRAIL SELL orders on this ticker at snapshot time.
        cancel_orders: the subset of ``existing_stops`` to cancel.
        new_stop_shares: shares a BUY / EXTEND trade will put under a new stop.
        recover_stop_shares: shares to put back under a stop because a stop
            covering them was cancelled.
    """
    ticker: str
    current_shares: int
    post_trade_shares: int
    existing_stops: tuple[OpenOrder, ...]
    cancel_orders: tuple[OpenOrder, ...]
    new_stop_shares: int
    recover_stop_shares: int

    @property
    def existing_stop_shares(self) -> int:
        return sum(o.open_qty for o in self.existing_stops)

    @property
    def kept_stop_shares(self) -> int:
        return self.existing_stop_shares - sum(o.open_qty for o in self.cancel_orders)

    @property
    def stop_shares_after(self) -> int:
        return self.kept_stop_shares + self.new_stop_shares + self.recover_stop_shares


@dataclass(frozen=True)
class Trade:
    """One proposed trade.

    All monetary values are USD. Share quantities are integer for equity
    ETFs (IB retail does not support fractional shares).

    Attributes:
        ticker: symbol
        action: BUY (new position), SELL (reduce or exit), EXTEND (add)
        current_shares: shares held before the trade
        target_shares: shares held after the trade
        delta_shares: signed integer (positive = buy, negative = sell)
        market_price: reference price from the snapshot (USD/share)
        delta_notional: |delta_shares| * market_price. Positive.
        est_cost: estimated commission + spread + slippage for this trade
        current_weight_pct: current market_value / NAV, before
        target_weight_pct: target dollar / NAV_after
        weight_gap_pct: target - current (informational)
    """
    ticker: str
    action: str
    current_shares: int
    target_shares: int
    delta_shares: int
    market_price: float
    delta_notional: float
    est_cost: float
    current_weight_pct: float
    target_weight_pct: float
    weight_gap_pct: float


@dataclass(frozen=True)
class FactorExposure:
    """One factor's portfolio-weighted score, before vs after."""
    factor: str
    before: float
    after: float
    delta: float


@dataclass(frozen=True)
class TradeProposal:
    """The complete blotter for a rebalance run.

    Attributes:
        trades: tuple of Trade rows (BUY / SELL / EXTEND). May be empty
            if no meaningful trade emerged from the comparison.
        turnover_notional: sum of |delta_notional| over all trades.
        turnover_pct_of_nav: turnover_notional / nav_before.
        total_est_cost: sum of per-trade est_cost.
        factor_exposures: portfolio-weighted factor scores before/after.
            Empty tuple if scores not supplied.
        investable_nav: NAV + cash_budget - cash_reserve. This is the
            dollar amount that target_weights sum to.
        cash_after: expected cash balance after all trades settle,
            excluding the reserve.
        n_positions_after: number of positions with non-zero target
            after applying all trades.
        warnings: list of soft warnings (e.g. "held-but-not-in-target",
            "cash reserve breached", "trade below min notional dropped").
    """
    trades: tuple[Trade, ...]
    turnover_notional: float
    turnover_pct_of_nav: float
    total_est_cost: float
    factor_exposures: tuple[FactorExposure, ...]
    investable_nav: float
    cash_after: float
    n_positions_after: int
    warnings: tuple[str, ...] = field(default_factory=tuple)
    stop_plan: tuple[StopPlan, ...] = field(default_factory=tuple)


# ────────────────────────────────────────────────────────────────
# Main entry point
# ────────────────────────────────────────────────────────────────

def propose_trades(
    snapshot: IBSnapshot,
    target_weights: pd.Series,
    cash_budget: float,
    policy: SmartBetaPolicy,
    factor_scores: Optional[pd.DataFrame] = None,
    cost_model: Optional[TransactionCostModel] = None,
    min_trade_notional: float = DEFAULT_MIN_TRADE_NOTIONAL,
    prices: Optional[pd.DataFrame] = None,
    deploy_surplus: bool = False,
) -> TradeProposal:
    """Compute the trade blotter that gets from `snapshot` to `target_weights`.

    Args:
        snapshot: read-only IB account snapshot (positions, cash, NAV).
        target_weights: pd.Series indexed by ticker. Non-negative,
            typically sums to 1.0. Zero-weight tickers are treated as
            "not held after this rebalance".
        cash_budget: additional USD the operator wants to deploy this
            cycle. May be 0.
        policy: SmartBetaPolicy — provides cash_reserve, drift_threshold,
            min_weight, max_weight bounds.
        factor_scores: optional DataFrame indexed by ticker, columns are
            factor names (momentum / quality / volatility / value).
            Used to compute factor-exposure before/after. Optional.
        cost_model: optional TransactionCostModel; defaults to the module
            default (2 bps spread + 2 bps slippage, $0 commission).
        min_trade_notional: drop any proposed trade below this dollar
            value. Prevents micro-orders that lose money to commission
            drag or minimum-lot issues.
        prices: optional wide DataFrame (dates × tickers) providing a
            fallback market price for tickers NOT held in the snapshot.
            The snapshot only carries prices for currently-held names;
            without this fallback, fresh BUYs get skipped with a
            "no market price" warning. When provided, uses the LAST
            available close per ticker.
        deploy_surplus: when True, a post-pass deploys any cash left
            above `policy.cash_reserve` into under-weight RETAINED
            positions that the asymmetric-drift whipsaw guard skipped
            (largest dollar gap first, capped at each position's target,
            each top-up >= min_trade_notional, never pushing cash below
            the reserve). Default False so pure rebalances keep the
            whipsaw guard exactly as pinned by
            TestCashNeutralityInvariant. The applet sets this True —
            its Step-1 "target cash reserve" semantics mean the
            operator explicitly wants cash deployed down to the
            reserve.

    Returns:
        TradeProposal.

    Preconditions checked:
        - target_weights >= 0 elementwise (raises)
        - snapshot.nav > 0 (raises)
        - cash_budget >= 0 (raises)
    """
    _validate(snapshot, target_weights, cash_budget)

    cost_model = cost_model or TransactionCostModel()

    # Investable NAV = current NAV + additional budget - cash reserve.
    # This is the dollar total that target_weights sum to.
    investable_nav = float(snapshot.nav) + float(cash_budget) - float(policy.cash_reserve)
    if investable_nav <= 0:
        return _empty_proposal(
            snapshot, cash_budget, keep_stops=policy.trailing_stop_pct > 0, warnings=(
                f"Investable NAV ({investable_nav:.2f}) after reserve "
                f"({policy.cash_reserve}) is not positive — no trades proposed.",
            ),
        )

    current = _current_dollar_map(snapshot)  # ticker -> (shares, price, mkt_value)
    warnings: list[str] = []
    trades: list[Trade] = []

    # Build a fallback price lookup for tickers NOT currently held. The
    # snapshot only carries prices for held names; without this fallback
    # a rebalance that proposes 25 fresh BUYs on the top-30 would emit
    # 25 "no market price" warnings and no BUY trades.
    fallback_price: dict[str, float] = {}
    if prices is not None and not prices.empty:
        last_row = prices.ffill().iloc[-1]
        fallback_price = {
            t: float(p) for t, p in last_row.items()
            if pd.notna(p) and p > 0
        }

    # Full universe of tickers to consider: union of current holdings and
    # target weights. Anything with target > 0 might be BUY/EXTEND;
    # anything held but with target = 0 is a SELL candidate.
    all_tickers = set(target_weights.index) | set(current.keys())

    # Cash-deployment mode: relax drift threshold for BUY/EXTEND when
    # the operator has explicitly asked to deploy new capital. Still
    # respect drift for SELL — no forced churn on the way in.
    cash_mode = cash_budget > 0
    drift = float(policy.drift_threshold) * (0.5 if cash_mode else 1.0)

    short_tickers = {p.ticker for p in snapshot.short_positions}

    for ticker in sorted(all_tickers):
        if ticker in short_tickers:
            warnings.append(
                f"{ticker}: account is short — covered to flat this run; any "
                f"target weight is bought on the next rebalance"
            )
            continue
        target_pct = float(target_weights.get(ticker, 0.0))
        current_shares, market_price, current_value = current.get(
            ticker, (0, 0.0, 0.0),
        )
        current_pct = current_value / float(snapshot.nav) if snapshot.nav > 0 else 0.0
        target_value = target_pct * investable_nav
        delta_value = target_value - current_value

        # Decide action + skip if inside drift threshold.
        # ASYMMETRIC drift (2026-07-10 fix following live over-invest incident):
        #   - Under-weight retained within drift → SKIP (whipsaw guard)
        #   - Over-weight retained within drift → PROCEED (cash discipline)
        #   - Retained beyond drift (either side) → PROCEED
        #   - Dropped from target (target_pct == 0) → ALWAYS PROCEED (full exit)
        # This closes the loophole where appreciated retained positions
        # accumulated overhang and pushed the total invested past the
        # available cash budget.
        if abs(delta_value) < 1e-6:
            continue
        if current_shares > 0 and target_pct > 0.0:
            gap_pct = target_pct - current_pct  # positive = under-weight
            if 0 <= gap_pct < drift:
                # Under-weight retained, within drift — skip (whipsaw guard).
                continue

        # Below-min notional filter (drop micro-trades regardless of side).
        if abs(delta_value) < min_trade_notional and current_shares > 0:
            warnings.append(
                f"{ticker}: delta {abs(delta_value):.0f} < min notional "
                f"{min_trade_notional:.0f} — skipped"
            )
            continue

        # Market price is required. If we don't have one from the snapshot,
        # fall back to the last close in the price cache (if provided).
        # If still no price, skip and warn — this is the final barrier.
        if market_price <= 0 and target_pct > 0:
            fallback = fallback_price.get(ticker, 0.0)
            if fallback > 0:
                market_price = fallback
            else:
                warnings.append(
                    f"{ticker}: no market price in snapshot or price cache — "
                    f"skipped BUY"
                )
                continue

        # Direction + share count.
        if target_pct == 0.0:
            # SELL full position.
            delta_shares = -int(current_shares)
            action = ACTION_SELL
            target_shares = 0
        elif current_shares == 0:
            # BUY fresh position. Round shares down so we do not overshoot.
            delta_shares = int(target_value / market_price)
            if delta_shares == 0:
                warnings.append(f"{ticker}: BUY sized 0 shares (price too high) — skipped")
                continue
            action = ACTION_BUY
            target_shares = delta_shares
        else:
            # Existing position. Adjust.
            new_shares = int(target_value / market_price)
            delta_shares = new_shares - int(current_shares)
            if delta_shares == 0:
                continue
            if delta_shares > 0:
                action = ACTION_EXTEND
            else:
                action = ACTION_SELL
            target_shares = new_shares

        delta_notional = abs(delta_shares) * market_price
        if delta_notional < min_trade_notional:
            # Post-rounding size fell below min — skip.
            warnings.append(
                f"{ticker}: post-rounding notional {delta_notional:.0f} < "
                f"min {min_trade_notional:.0f} — skipped"
            )
            continue

        est_cost = cost_model.calculate_trade_cost(
            delta_notional, is_buy=(delta_shares > 0),
        )

        trades.append(Trade(
            ticker=ticker,
            action=action,
            current_shares=int(current_shares),
            target_shares=int(target_shares),
            delta_shares=int(delta_shares),
            market_price=float(market_price),
            delta_notional=float(delta_notional),
            est_cost=float(est_cost),
            current_weight_pct=float(current_pct),
            target_weight_pct=float(target_pct),
            weight_gap_pct=float(target_pct - current_pct),
        ))

    # ────────────────────────────────────────────────────────────
    # CASH-NEUTRALITY INVARIANT (2026-07-10 fix)
    # ────────────────────────────────────────────────────────────
    # After Change 2 (asymmetric drift) the raw trade list may still
    # over-invest if the operator has a large ratio of new BUYs to
    # SELLs (e.g. a full universe rotation). Enforce a hard cap:
    #     buys - sells  <=  available_cash
    # When violated, scale every BUY / EXTEND down proportionally.
    # SELLs are never touched (do not force churn).
    # ────────────────────────────────────────────────────────────
    # LONG-ONLY: cover every short to flat (2026-09-15)
    # ────────────────────────────────────────────────────────────
    # A short is always closed in full, whatever its size, and is never
    # scaled by the cash cap below.
    for p in snapshot.short_positions:
        shares = int(round(-float(p.shares)))
        if shares <= 0:
            continue
        price = float(p.market_price) if p.market_price > 0 else fallback_price.get(p.ticker, 0.0)
        notional = shares * price
        cur_pct = float(p.market_value) / float(snapshot.nav) if snapshot.nav > 0 else 0.0
        trades.append(Trade(
            ticker=p.ticker, action=ACTION_COVER,
            current_shares=-shares, target_shares=0, delta_shares=shares,
            market_price=price, delta_notional=float(notional),
            est_cost=float(cost_model.calculate_trade_cost(notional, is_buy=True)),
            current_weight_pct=cur_pct, target_weight_pct=0.0,
            weight_gap_pct=-cur_pct,
        ))
        warnings.append(
            f"{p.ticker}: short {shares} shares — COVER to flat (long-only mandate)"
        )

    cover_notional = sum(t.delta_notional for t in trades if t.action == ACTION_COVER)
    available_cash = (
        float(snapshot.cash) + float(cash_budget) - float(policy.cash_reserve)
        - cover_notional
    )
    buys_notional = sum(
        t.delta_notional for t in trades
        if t.delta_shares > 0 and t.action != ACTION_COVER
    )
    sells_notional = sum(t.delta_notional for t in trades if t.delta_shares < 0)
    net_cash_out = buys_notional - sells_notional

    if net_cash_out > available_cash + 1e-6 and buys_notional > 0:
        max_allowed_buys = max(available_cash + sells_notional, 0.0)
        scale = max_allowed_buys / buys_notional
        rebuilt: list[Trade] = []
        for t in trades:
            if t.delta_shares <= 0 or t.action == ACTION_COVER:
                rebuilt.append(t)
                continue
            new_shares = int(t.delta_shares * scale)
            if new_shares == 0:
                # Scaled below one share — drop this BUY entirely and note.
                warnings.append(
                    f"{t.ticker}: BUY scaled to 0 shares by cash cap — dropped"
                )
                continue
            new_notional = new_shares * t.market_price
            if new_notional < min_trade_notional:
                warnings.append(
                    f"{t.ticker}: BUY scaled below min notional "
                    f"{min_trade_notional:.0f} — dropped"
                )
                continue
            new_cost = cost_model.calculate_trade_cost(new_notional, is_buy=True)
            new_target_shares = int(t.current_shares) + new_shares
            rebuilt.append(Trade(
                ticker=t.ticker, action=t.action,
                current_shares=int(t.current_shares),
                target_shares=new_target_shares,
                delta_shares=new_shares,
                market_price=t.market_price,
                delta_notional=float(new_notional),
                est_cost=float(new_cost),
                current_weight_pct=t.current_weight_pct,
                target_weight_pct=t.target_weight_pct,
                weight_gap_pct=t.weight_gap_pct,
            ))
        trades = rebuilt
        warnings.append(
            f"Proposal cash-constrained — BUY notionals scaled to "
            f"{scale:.1%} of intended (available cash "
            f"${available_cash:,.0f}, raw BUYs ${buys_notional:,.0f}, "
            f"SELLs ${sells_notional:,.0f}). Reduces exposure but "
            f"preserves relative BUY weights."
        )

    # ────────────────────────────────────────────────────────────
    # SURPLUS DEPLOYMENT — deploy-to-reserve (2026-08-28)
    # ────────────────────────────────────────────────────────────
    # Root cause this addresses: with drift_threshold = 5pp of NAV and
    # ~30 positions of 2-6% weight each, a retained position can never
    # be under-weight by more than its own target weight, so the
    # whipsaw guard skips EVERY retained top-up. SELLs (exits + trims)
    # then raise more cash than the BUYs absorb and the excess pools
    # above the reserve. When the operator has explicitly set a target
    # reserve (deploy_surplus=True), route that excess back into the
    # under-weight retained names. Each top-up is capped at the
    # position's target, so this can never overshoot; the loop budget
    # is the surplus itself, so cash can never fall below the reserve.
    if deploy_surplus:
        buys_now = sum(t.delta_notional for t in trades if t.delta_shares > 0)
        sells_now = sum(t.delta_notional for t in trades if t.delta_shares < 0)
        costs_now = sum(t.est_cost for t in trades)
        surplus = (
            float(snapshot.cash) + float(cash_budget)
            + sells_now - buys_now - costs_now
            - float(policy.cash_reserve)
        )
        if surplus > min_trade_notional:
            traded_tickers = {t.ticker for t in trades}
            candidates: list[tuple[float, str, float, float, float]] = []
            for ticker in target_weights.index:
                tgt_pct = float(target_weights.get(ticker, 0.0))
                if tgt_pct <= 0.0 or ticker in traded_tickers:
                    continue
                cur_shares, price, cur_value = current.get(ticker, (0, 0.0, 0.0))
                if cur_shares <= 0:
                    continue  # fresh BUYs were already sized to full target
                if price <= 0:
                    price = fallback_price.get(ticker, 0.0)
                if price <= 0:
                    continue
                gap_value = tgt_pct * investable_nav - cur_value
                if gap_value >= min_trade_notional:
                    candidates.append(
                        (gap_value, ticker, float(cur_shares), price, cur_value)
                    )

            candidates.sort(reverse=True)  # largest dollar gap first
            deployed = 0.0
            n_topped = 0
            for gap_value, ticker, cur_shares, price, cur_value in candidates:
                alloc = min(gap_value, surplus)
                add_shares = int(alloc / price)
                notional = add_shares * price
                if add_shares == 0 or notional < min_trade_notional:
                    continue
                cost = cost_model.calculate_trade_cost(notional, is_buy=True)
                if notional + cost > surplus:
                    continue
                cur_pct = cur_value / float(snapshot.nav) if snapshot.nav > 0 else 0.0
                tgt_pct = float(target_weights.get(ticker, 0.0))
                trades.append(Trade(
                    ticker=ticker, action=ACTION_EXTEND,
                    current_shares=int(cur_shares),
                    target_shares=int(cur_shares) + add_shares,
                    delta_shares=add_shares,
                    market_price=float(price),
                    delta_notional=float(notional),
                    est_cost=float(cost),
                    current_weight_pct=float(cur_pct),
                    target_weight_pct=float(tgt_pct),
                    weight_gap_pct=float(tgt_pct - cur_pct),
                ))
                surplus -= notional + cost
                deployed += notional
                n_topped += 1
                if surplus < min_trade_notional:
                    break
            if n_topped:
                warnings.append(
                    f"Deploy-to-reserve: topped up {n_topped} under-weight "
                    f"retained position(s) with ${deployed:,.0f} of surplus "
                    f"cash (target reserve ${policy.cash_reserve:,.0f})."
                )

    # Aggregate metrics.
    turnover_notional = sum(t.delta_notional for t in trades)
    turnover_pct = turnover_notional / float(snapshot.nav) if snapshot.nav > 0 else 0.0
    total_cost = sum(t.est_cost for t in trades)

    # Cash after: current cash + sells - buys - costs. Reserve stays put.
    net_buy = sum(t.delta_notional for t in trades if t.delta_shares > 0)
    net_sell = sum(t.delta_notional for t in trades if t.delta_shares < 0)
    cash_after = float(snapshot.cash) + float(cash_budget) + net_sell - net_buy - total_cost

    if cash_after < policy.cash_reserve - 1.0:  # tiny tolerance
        warnings.append(
            f"Post-trade cash {cash_after:.0f} would fall below the "
            f"cash reserve {policy.cash_reserve:.0f} — review sizing."
        )

    # Positions after: anything with target_pct > 0 OR (current > 0 AND not fully sold).
    positions_after = _count_positions_after(current, target_weights, trades)

    exposures = _factor_exposures(
        current, target_weights, factor_scores,
        current_nav=snapshot.nav, investable_nav=investable_nav,
    ) if factor_scores is not None and not factor_scores.empty else ()

    stop_plan = plan_stops(snapshot, trades, keep_stops=policy.trailing_stop_pct > 0)
    n_cancel = sum(len(s.cancel_orders) for s in stop_plan)
    if n_cancel:
        warnings.append(
            f"Stops: cancel {n_cancel} trailing stop(s) that would exceed shares held "
            f"after the trades; re-cover {sum(s.recover_stop_shares for s in stop_plan):,} "
            f"shares with fresh stops."
        )
    unprotected = [s for s in stop_plan if s.post_trade_shares > s.stop_shares_after] \
        if policy.trailing_stop_pct > 0 else []
    for s in unprotected:
        warnings.append(
            f"{s.ticker}: {s.post_trade_shares - s.stop_shares_after} shares held "
            f"after the trades have no trailing stop"
        )

    proposal = TradeProposal(
        trades=tuple(trades),
        turnover_notional=float(turnover_notional),
        turnover_pct_of_nav=float(turnover_pct),
        total_est_cost=float(total_cost),
        factor_exposures=exposures,
        investable_nav=float(investable_nav),
        cash_after=float(cash_after),
        n_positions_after=int(positions_after),
        warnings=tuple(warnings),
        stop_plan=stop_plan,
    )
    violations = validate_long_only(proposal)
    if violations:
        raise LongOnlyViolation("; ".join(violations))
    return proposal


# ────────────────────────────────────────────────────────────────
# Long-only: stop plan and invariant
# ────────────────────────────────────────────────────────────────

def plan_stops(
    snapshot: IBSnapshot, trades: list[Trade], keep_stops: bool = True,
) -> tuple[StopPlan, ...]:
    """Reconcile trailing stops with the shares held after ``trades``.

    With ``keep_stops=False`` (policy has no trailing stop) every existing stop
    is cancelled and nothing is re-covered; the account carries no resting
    orders at all.

    For every ticker with a stop, a position or a trade: if the stops left in
    place plus the stop a BUY / EXTEND will add exceed the post-trade shares,
    cancel existing stops, smallest first, until they fit; then re-cover any
    shares whose stop was cancelled with one fresh stop. Stops are never
    cancelled when they already fit, so an EXTEND keeps its older stops and
    their high-water marks.

    Args:
        snapshot: account state before the trades (positions and open orders).
        trades: the proposal's trades.
        keep_stops: False retires the stop entirely.

    Returns:
        One :class:`StopPlan` per ticker, sorted by ticker.
    """
    held = {p.ticker: int(p.shares) for p in snapshot.long_positions}
    post = dict(held)
    new_stops: dict[str, int] = {}
    for t in trades:
        post[t.ticker] = max(int(t.target_shares), 0)
        if t.action in (ACTION_BUY, ACTION_EXTEND) and t.delta_shares > 0:
            new_stops[t.ticker] = new_stops.get(t.ticker, 0) + int(t.delta_shares)

    stops: dict[str, list[OpenOrder]] = {}
    for o in snapshot.open_trails:
        stops.setdefault(o.ticker, []).append(o)

    plans: list[StopPlan] = []
    for ticker in sorted(set(post) | set(stops) | set(new_stops)):
        existing = sorted(stops.get(ticker, []), key=lambda o: (o.open_qty, o.order_id))
        post_shares = post.get(ticker, 0)
        new_shares = new_stops.get(ticker, 0) if keep_stops else 0
        kept = sum(o.open_qty for o in existing)
        cancel: list[OpenOrder] = []
        for o in existing:
            if keep_stops and kept + new_shares <= post_shares:
                break
            cancel.append(o)
            kept -= o.open_qty
        recover = max(post_shares - kept - new_shares, 0) if (cancel and keep_stops) else 0
        plans.append(StopPlan(
            ticker=ticker, current_shares=held.get(ticker, 0),
            post_trade_shares=post_shares, existing_stops=tuple(existing),
            cancel_orders=tuple(cancel), new_stop_shares=new_shares,
            recover_stop_shares=recover,
        ))
    return tuple(plans)


def validate_long_only(proposal: TradeProposal) -> list[str]:
    """Check that executing ``proposal`` cannot leave the account short.

    Pure arithmetic on the proposal, so execution can re-check it immediately
    before sending without trusting how it was built.

    Returns:
        Human-readable violations; empty when the proposal is long-only.
    """
    out: list[str] = []
    for t in proposal.trades:
        if t.target_shares < 0:
            out.append(f"{t.ticker}: target {t.target_shares} shares is short")
        if t.action == ACTION_SELL and (t.delta_shares >= 0 or -t.delta_shares > t.current_shares):
            out.append(f"{t.ticker}: SELL {-t.delta_shares} exceeds {t.current_shares} held")
        if t.action == ACTION_COVER and not (
            t.current_shares < 0 and t.target_shares == 0 and t.delta_shares == -t.current_shares
        ):
            out.append(f"{t.ticker}: COVER does not close the short exactly to flat")
        if t.action in (ACTION_BUY, ACTION_EXTEND) and t.delta_shares <= 0:
            out.append(f"{t.ticker}: {t.action} with non-positive quantity")
    planned = {s.ticker: s for s in proposal.stop_plan}
    for t in proposal.trades:
        if t.ticker not in planned:
            out.append(f"{t.ticker}: traded but missing from the stop plan")
    for s in proposal.stop_plan:
        if s.stop_shares_after > s.post_trade_shares:
            out.append(
                f"{s.ticker}: stops for {s.stop_shares_after} shares would exceed "
                f"{s.post_trade_shares} held after the trades"
            )
    return out


# ────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────

def _validate(snapshot: IBSnapshot, target_weights: pd.Series,
              cash_budget: float) -> None:
    if snapshot.nav <= 0:
        raise ValueError(f"snapshot.nav must be positive; got {snapshot.nav}")
    if cash_budget < 0:
        raise ValueError(f"cash_budget must be >= 0; got {cash_budget}")
    if (target_weights < -1e-9).any():
        bad = target_weights[target_weights < -1e-9]
        raise ValueError(f"target_weights must be non-negative; got: {bad.to_dict()}")


def _current_dollar_map(snapshot: IBSnapshot) -> dict[str, tuple[float, float, float]]:
    """ticker -> (shares, market_price, market_value)."""
    out: dict[str, tuple[float, float, float]] = {}
    for p in snapshot.long_positions:
        out[p.ticker] = (p.shares, p.market_price, p.market_value)
    return out


def _count_positions_after(current: dict, target: pd.Series,
                            trades: list[Trade]) -> int:
    """Count non-zero positions after applying trades."""
    after: dict[str, float] = {t: shares for t, (shares, _, _) in current.items()}
    for tr in trades:
        after[tr.ticker] = tr.target_shares
    return sum(1 for shares in after.values() if shares > 0)


def _factor_exposures(
    current: dict[str, tuple[float, float, float]],
    target_weights: pd.Series,
    factor_scores: pd.DataFrame,
    current_nav: float,
    investable_nav: float,
) -> tuple[FactorExposure, ...]:
    """Compute portfolio-weighted factor scores before vs after."""
    # Before: current dollar weights on the current NAV.
    before_weights = pd.Series({
        t: mv / current_nav for t, (_, _, mv) in current.items()
    }, dtype=float) if current_nav > 0 else pd.Series(dtype=float)
    # After: target weights on the investable NAV (as fraction of NAV,
    # so cash residual dilutes the exposure).
    after_weights = target_weights.copy() * (investable_nav / current_nav) \
        if current_nav > 0 else target_weights.copy()

    out: list[FactorExposure] = []
    for factor in factor_scores.columns:
        scores = factor_scores[factor]
        b = _weighted_mean(before_weights, scores)
        a = _weighted_mean(after_weights, scores)
        out.append(FactorExposure(factor=factor, before=b, after=a, delta=a - b))
    return tuple(out)


def _weighted_mean(weights: pd.Series, scores: pd.Series) -> float:
    """Dollar-weighted mean of scores over holdings. NaN scores skipped
    but their weight is not renormalised — a missing score reduces
    coverage rather than distorts the mean."""
    if weights.empty:
        return float("nan")
    aligned = weights.reindex(scores.index).fillna(0.0)
    valid = ~scores.isna()
    aligned = aligned[valid]
    scores = scores[valid]
    total_weight = aligned.sum()
    if total_weight <= 0:
        return float("nan")
    return float((aligned * scores).sum() / total_weight)


def _empty_proposal(snapshot: IBSnapshot, cash_budget: float,
                     warnings: tuple[str, ...], keep_stops: bool = True) -> TradeProposal:
    return TradeProposal(
        trades=tuple(),
        turnover_notional=0.0,
        turnover_pct_of_nav=0.0,
        total_est_cost=0.0,
        factor_exposures=tuple(),
        investable_nav=float(snapshot.nav) + float(cash_budget),
        cash_after=float(snapshot.cash) + float(cash_budget),
        n_positions_after=len(tuple(p for p in snapshot.long_positions)),
        warnings=warnings,
        stop_plan=plan_stops(snapshot, [], keep_stops=keep_stops),
    )
