"""Long-only invariant: no stop may ever sell shares the account does not hold.

Regression for 2026-09-15. Sells left their trailing stops in place, so 67
funds carried more stop shares than were held, and three stops had already
fired into shorts. The IMOM chain, from the audit logs: bought 290 with a
290-share stop on 2026-07-10; sold 24 on 2026-07-17 with the stop left at 290;
the stop later fired and sold 290 of 266 held, leaving the account short 24.

Pins both halves of the fix: the proposal's stop plan and cover trades, and
the exact order payloads and ordering in execution.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from src.portfolio.execution import execute_proposal
from src.portfolio.ib_state import IBSnapshot, OpenOrder, Position
from src.portfolio.policy import FactorLookbacks, FactorWeights, SmartBetaPolicy
from src.portfolio.proposal import (
    ACTION_COVER, ACTION_EXTEND, ACTION_SELL,
    LongOnlyViolation, StopPlan, Trade, plan_stops, propose_trades,
    validate_long_only,
)

pytestmark = pytest.mark.unit


def _policy() -> SmartBetaPolicy:
    return SmartBetaPolicy(
        name="long-only-test", version=1, num_positions=5,
        min_weight=0.02, max_weight=0.30,
        factor_weights=FactorWeights(0.35, 0.30, 0.20, 0.15),
        factor_lookbacks=FactorLookbacks(252, 21, 252, 252, 60),
        rebalance_frequency="bimonthly", drift_threshold=0.05,
        trailing_stop_pct=0.10,
        cash_reserve=0.0, risk_aversion=1.0,
    )


def _pos(ticker: str, shares: float, price: float = 50.0) -> Position:
    return Position(ticker=ticker, conid=1, shares=shares, avg_cost=price,
                    market_price=price, market_value=shares * price,
                    unrealized_pnl=0.0, daily_pnl=0.0)


def _stop(ticker: str, qty: int, perm: int, client: int = 40) -> OpenOrder:
    return OpenOrder(ticker=ticker, action="SELL", order_type="TRAIL", total_qty=qty,
                     filled_qty=0, remaining_qty=qty, limit_price=None, stop_price=None,
                     trailing_percent=10.0, tif="GTC", status="PreSubmitted",
                     order_id=perm, perm_id=perm, client_id=client)


def _snap(positions=(), stops=(), cash: float = 10_000.0, nav: float = 100_000.0) -> IBSnapshot:
    return IBSnapshot(account="T", timestamp=datetime(2026, 9, 15, 14, 0), nav=nav, cash=cash,
                      buying_power=cash, gross_position_value=nav - cash,
                      realized_pnl_reported=0.0, unrealized_pnl_reported=0.0, daily_pnl=0.0,
                      excess_liquidity=cash, available_funds=cash, maint_margin=0.0,
                      init_margin=0.0, positions=tuple(positions), open_orders=tuple(stops))


def _trade(ticker: str, action: str, current: int, delta: int, price: float = 10.0) -> Trade:
    return Trade(ticker=ticker, action=action, current_shares=current,
                 target_shares=current + delta, delta_shares=delta, market_price=price,
                 delta_notional=abs(delta) * price, est_cost=0.0, current_weight_pct=0.0,
                 target_weight_pct=0.0, weight_gap_pct=0.0)


# ── Proposal: stop plan ──────────────────────────────────────────

def test_full_sell_cancels_its_stop():
    snap = _snap([_pos("AVUV", 100)], [_stop("AVUV", 100, 555)])
    proposal = propose_trades(snap, pd.Series(dtype=float), 0.0, _policy())
    (sell,) = proposal.trades
    assert (sell.action, sell.delta_shares) == (ACTION_SELL, -100)
    (plan,) = proposal.stop_plan
    assert [o.perm_id for o in plan.cancel_orders] == [555]
    assert plan.stop_shares_after == 0 and plan.recover_stop_shares == 0


def test_partial_sell_resizes_the_stop_the_imom_case():
    snap = _snap([_pos("IMOM", 290, 10.0)], [_stop("IMOM", 290, 114)])
    (plan,) = plan_stops(snap, [_trade("IMOM", ACTION_SELL, 290, -24)])
    assert [o.perm_id for o in plan.cancel_orders] == [114]
    assert plan.recover_stop_shares == 266
    assert plan.stop_shares_after == plan.post_trade_shares == 266


def test_orphan_stop_on_a_fund_no_longer_held_is_cancelled():
    (plan,) = plan_stops(_snap([], [_stop("SCHF", 763, 7)]), [])
    assert [o.perm_id for o in plan.cancel_orders] == [7]
    assert plan.stop_shares_after == 0


def test_extend_keeps_existing_stops_and_their_high_water_marks():
    snap = _snap([_pos("VTV", 100)], [_stop("VTV", 100, 9)])
    (plan,) = plan_stops(snap, [_trade("VTV", ACTION_EXTEND, 100, 20)])
    assert plan.cancel_orders == () and plan.new_stop_shares == 20
    assert plan.stop_shares_after == 120


def test_stacked_stops_cancel_the_smallest_first():
    snap = _snap([_pos("VYMI", 183)], [_stop("VYMI", 110, 1), _stop("VYMI", 73, 2), _stop("VYMI", 12, 3)])
    (plan,) = plan_stops(snap, [])
    assert [o.perm_id for o in plan.cancel_orders] == [3]
    assert plan.stop_shares_after == 183 and plan.recover_stop_shares == 0


def test_short_is_covered_in_full_even_with_no_cash():
    snap = _snap([_pos("EWH", -38, 30.0)], cash=0.0)
    proposal = propose_trades(snap, pd.Series(dtype=float), 0.0, _policy())
    (cover,) = proposal.trades
    assert (cover.action, cover.current_shares, cover.delta_shares, cover.target_shares) == (
        ACTION_COVER, -38, 38, 0)
    (plan,) = proposal.stop_plan
    assert plan.stop_shares_after == 0


def test_validation_rejects_stops_above_the_holding():
    bad = StopPlan(ticker="X", current_shares=10, post_trade_shares=10,
                   existing_stops=(_stop("X", 15, 1),), cancel_orders=(),
                   new_stop_shares=0, recover_stop_shares=0)
    proposal = propose_trades(_snap([_pos("X", 10)]), pd.Series({"X": 0.005}), 0.0, _policy())
    object.__setattr__(proposal, "stop_plan", (bad,))
    assert any("exceed" in v for v in validate_long_only(proposal))


# ── Execution: ordering and exact payloads ───────────────────────

class _Status:
    def __init__(self, status: str) -> None:
        self.status = status


class _Order:
    def __init__(self, perm: int = 0) -> None:
        self.permId, self.orderId = perm, perm


class _Trade:
    def __init__(self, order, status: str) -> None:
        self.order, self.orderStatus = order, _Status(status)


class StubIB:
    """Records every cancel and placement, in order."""

    def __init__(self, working=(), uncancellable=(), dead=()) -> None:
        self.events: list[tuple] = []
        self.working = {p: _Trade(_Order(p), "PreSubmitted") for p in working}
        self.uncancellable, self.dead, self.next_id = set(uncancellable), set(dead), 1000

    def qualifyContracts(self, *contracts) -> None:
        pass

    def reqOpenOrders(self):
        return list(self.working.values())

    def cancelOrder(self, order) -> None:
        self.events.append(("cancel", order.permId))
        if order.permId not in self.uncancellable:
            self.working[order.permId].orderStatus.status = "Cancelled"

    def placeOrder(self, contract, order):
        order.orderId, self.next_id = self.next_id, self.next_id + 1
        self.events.append(("place", contract.symbol, order.action,
                            int(order.totalQuantity), order.orderType))
        if (contract.symbol, order.action) in self.dead:
            return _Trade(order, "Inactive")
        return _Trade(order, "PreSubmitted" if order.orderType == "TRAIL" else "Filled")

    def sleep(self, seconds: float) -> None:
        pass


def _live(proposal, ib, tmp_path):
    return execute_proposal(proposal, _policy(), ib=ib, dry_run=False, audit_dir=tmp_path,
                            ack_wait_sec=0.0)


def test_stop_is_cancelled_before_the_sell_and_no_new_stop_follows(tmp_path):
    snap = _snap([_pos("AVUV", 100)], [_stop("AVUV", 100, 555)])
    ib = StubIB(working=[555])
    receipt = _live(propose_trades(snap, pd.Series(dtype=float), 0.0, _policy()), ib, tmp_path)
    assert ib.events == [("cancel", 555), ("place", "AVUV", "SELL", 100, "MKT")]
    assert receipt.cancel_results[0].status == "Cancelled"


def test_partial_sell_places_the_resized_stop_after_the_sell(tmp_path):
    snap = _snap([_pos("IMOM", 290, 10.0)], [_stop("IMOM", 290, 114)])
    trades = [_trade("IMOM", ACTION_SELL, 290, -24)]
    proposal = propose_trades(snap, pd.Series(dtype=float), 0.0, _policy())
    object.__setattr__(proposal, "trades", tuple(trades))
    object.__setattr__(proposal, "stop_plan", plan_stops(snap, trades))
    ib = StubIB(working=[114])
    _live(proposal, ib, tmp_path)
    assert ib.events == [("cancel", 114), ("place", "IMOM", "SELL", 24, "MKT"),
                         ("place", "IMOM", "SELL", 266, "TRAIL")]


def test_uncancellable_stop_blocks_the_sell(tmp_path):
    snap = _snap([_pos("AVUV", 100)], [_stop("AVUV", 100, 555)])
    ib = StubIB(working=[555], uncancellable=[555])
    receipt = _live(propose_trades(snap, pd.Series(dtype=float), 0.0, _policy()), ib, tmp_path)
    assert ("place", "AVUV", "SELL", 100, "MKT") not in ib.events
    assert receipt.results[0].status == "ERROR" and receipt.errors


def test_dead_sell_restores_protection(tmp_path):
    snap = _snap([_pos("VIDI", 261)], [_stop("VIDI", 166, 42)])
    ib = StubIB(working=[42], dead=[("VIDI", "SELL")])
    _live(propose_trades(snap, pd.Series(dtype=float), 0.0, _policy()), ib, tmp_path)
    assert ib.events == [("cancel", 42), ("place", "VIDI", "SELL", 261, "MKT"),
                         ("place", "VIDI", "SELL", 261, "TRAIL")]


def test_cover_buys_to_flat_with_no_trailing_stop(tmp_path):
    ib = StubIB()
    proposal = propose_trades(_snap([_pos("FAAR", -33, 30.0)]), pd.Series(dtype=float), 0.0, _policy())
    _live(proposal, ib, tmp_path)
    assert ib.events == [("place", "FAAR", "BUY", 33, "MKT")]


def test_no_stop_is_attached_to_a_dead_buy(tmp_path):
    snap = _snap([_pos("VTV", 100)], [])
    trades = [_trade("VTV", ACTION_EXTEND, 100, 20)]
    proposal = propose_trades(snap, pd.Series(dtype=float), 0.0, _policy())
    object.__setattr__(proposal, "trades", tuple(trades))
    object.__setattr__(proposal, "stop_plan", plan_stops(snap, trades))
    ib = StubIB(dead=[("VTV", "BUY")])
    _live(proposal, ib, tmp_path)
    assert ib.events == [("place", "VTV", "BUY", 20, "MKT")]


def test_refuses_to_send_a_proposal_that_could_go_short(tmp_path):
    snap = _snap([_pos("X", 10)])
    proposal = propose_trades(snap, pd.Series(dtype=float), 0.0, _policy())
    object.__setattr__(proposal, "trades", (_trade("X", ACTION_SELL, 10, -15),))
    ib = StubIB()
    with pytest.raises(LongOnlyViolation, match="refusing to execute"):
        _live(proposal, ib, tmp_path)
    assert ib.events == []


# ── Stop retired (operator decision 2026-09-15) ──────────────────

def _no_stop_policy() -> SmartBetaPolicy:
    import dataclasses
    return dataclasses.replace(_policy(), trailing_stop_pct=0.0)


def test_no_stop_policy_cancels_every_existing_stop_and_attaches_none(tmp_path):
    """With trailing_stop_pct = 0 the account carries no resting orders: existing
    stops are cancelled first and no TRAIL follows a buy."""
    snap = _snap([_pos("VTV", 100), _pos("SCHD", 50)], [_stop("VTV", 100, 1), _stop("SCHD", 50, 2)])
    proposal = propose_trades(snap, pd.Series({"VTV": 0.6, "SCHD": 0.0}), 0.0, _no_stop_policy())
    cancels = sorted(o.perm_id for s in proposal.stop_plan for o in s.cancel_orders)
    assert cancels == [1, 2]
    assert all(s.recover_stop_shares == 0 and s.new_stop_shares == 0 for s in proposal.stop_plan)
    assert not any("no trailing stop" in w for w in proposal.warnings)
    ib = StubIB(working=[1, 2])
    execute_proposal(proposal, _no_stop_policy(), ib=ib, dry_run=False, audit_dir=tmp_path, ack_wait_sec=0.0)
    assert [e for e in ib.events if e[0] == "cancel"] == [("cancel", 2), ("cancel", 1)]  # by ticker
    assert ib.events.index(("cancel", 2)) < ib.events.index(("place", "SCHD", "SELL", 50, "MKT"))
    assert not [e for e in ib.events if e[0] == "place" and e[4] == "TRAIL"]
    assert ("place", "SCHD", "SELL", 50, "MKT") in ib.events


def test_no_stop_policy_buy_gets_no_trail(tmp_path):
    snap = _snap([_pos("VTV", 100)], [])
    trades = [_trade("VTV", ACTION_EXTEND, 100, 20)]
    proposal = propose_trades(snap, pd.Series(dtype=float), 0.0, _no_stop_policy())
    object.__setattr__(proposal, "trades", tuple(trades))
    object.__setattr__(proposal, "stop_plan", plan_stops(snap, trades, keep_stops=False))
    ib = StubIB()
    execute_proposal(proposal, _no_stop_policy(), ib=ib, dry_run=False, audit_dir=tmp_path, ack_wait_sec=0.0)
    assert ib.events == [("place", "VTV", "BUY", 20, "MKT")]
