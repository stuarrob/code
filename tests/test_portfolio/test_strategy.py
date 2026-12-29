"""Known-answer tests for the strategy's target and drift check."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

import dataclasses

from src.portfolio.ib_state import IBSnapshot, Position
from src.portfolio.policy import load_policy
from src.portfolio.proposal import propose_trades
from src.portfolio.strategy import check_drift, checked_snapshot, target_weights
from tests.test_portfolio.policy_factory import make_policy

pytestmark = pytest.mark.unit

POLICY = make_policy(tickers=("IWMO", "IWQU"), drift=0.05)


def _snap(nav: float = 1e6, cash: float = 0.0, orders: tuple = (), **values: float) -> IBSnapshot:
    positions = tuple(
        Position(ticker=t, conid=i, shares=(1.0 if v >= 0 else -1.0), avg_cost=1.0,
                 market_price=abs(v), market_value=v, unrealized_pnl=0.0, daily_pnl=0.0)
        for i, (t, v) in enumerate(values.items()))
    return IBSnapshot(account="U1", timestamp=datetime(2026, 12, 27), nav=nav, cash=cash,
                      buying_power=0.0, gross_position_value=0.0, realized_pnl_reported=0.0,
                      unrealized_pnl_reported=0.0, daily_pnl=0.0, excess_liquidity=0.0,
                      available_funds=0.0, maint_margin=0.0, init_margin=0.0,
                      positions=positions, open_orders=orders)


def test_target_weights_follow_the_policy():
    assert target_weights(POLICY).to_dict() == {"IWMO": 0.5, "IWQU": 0.5}


def test_inside_band_needs_no_rebalance():
    check = check_drift(_snap(IWMO=54_000, IWQU=46_000), POLICY)   # 54/46: drift 4 points
    assert check.current.round(6).to_dict() == {"IWMO": 0.54, "IWQU": 0.46}
    assert check.max_abs_drift == pytest.approx(0.04)
    assert not check.needs_rebalance and check.reasons == ()


def test_beyond_band_needs_rebalance():
    check = check_drift(_snap(IWMO=56_000, IWQU=44_000), POLICY)   # 56/44: drift 6 points
    assert check.needs_rebalance
    assert check.drift["IWMO"] == pytest.approx(0.06)
    assert "IWMO is +6.0% from target" in check.reasons[0]


def test_off_strategy_holdings_force_a_rebalance_even_inside_band():
    check = check_drift(_snap(IWMO=50_000, IWQU=50_000, SCHD=18_000, VTV=15_000), POLICY)
    assert check.off_target == ("SCHD", "VTV")
    assert check.max_abs_drift == pytest.approx(0.0)   # off-strategy value is not drift
    assert check.needs_rebalance


def test_holding_no_target_fund_needs_rebalance():
    check = check_drift(_snap(), POLICY)
    assert check.needs_rebalance and check.reasons == ("no target fund is held yet",)


def test_short_positions_are_not_read_as_holdings():
    check = check_drift(_snap(IWMO=50_000, IWQU=50_000, EWH=-1_000), POLICY)
    assert check.off_target == () and not check.needs_rebalance


def test_shipped_policy_sells_ibta_into_the_three_funds():
    """The live case (record 0031): IBTA and US ETFs sold, reserve + withdrawal kept."""
    policy = load_policy()
    keep = dataclasses.replace(policy, cash_reserve=policy.cash_reserve + 20_000)
    snap = _snap(nav=426_953, cash=283_163, SCHD=18_197, VTV=15_633, IBTA=109_960)
    prices = pd.DataFrame({"IWMO": [101.22], "IWQU": [87.10], "IWVL": [60.0]})
    proposal = propose_trades(checked_snapshot(snap), target_weights(keep),
                              cash_budget=0.0, policy=keep, prices=prices, deploy_surplus=True)
    sells = {t.ticker for t in proposal.trades if t.action == "SELL"}
    buys = {t.ticker: t.delta_notional for t in proposal.trades if t.action == "BUY"}
    assert sells == {"IBTA", "SCHD", "VTV"} and set(buys) == {"IWMO", "IWQU", "IWVL"}
    assert max(buys.values()) - min(buys.values()) < 250   # equal thirds, to whole shares
    assert 50_000 <= proposal.cash_after_at_limits < 50_250   # fully invested if every limit is hit
