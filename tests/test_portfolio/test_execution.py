"""Unit tests for `src.portfolio.execution` — the only path that places orders.

Per CLAUDE.md: "Stop-loss and order-construction changes require explicit unit
tests that pin the trigger condition or the exact order payload."

IB is mocked at the module boundary by `ib_stub.StubIB`, which records every
contract lookup and placement. Pinned here:
  - exact payloads: contract id, route, side, quantity, LMT price, DAY, account;
  - contracts by identity: ISIN and USD for policy funds, contract id for held;
  - sells finish before buys, and buys need confirmed cash;
  - send-time guards: account, stale proposal, duplicate send, non-stock;
  - retry of the unfilled remainder only, never the original quantity;
  - trailing stops (when a policy has one) only after accepted buys.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.portfolio.execution import (
    AccountMismatchError, ContractResolutionError, DuplicateSendError,
    ExecutionReceipt, OrderResult, StaleProposalError,
    execute_proposal, limit_price, refresh_receipt_from_ib, retry_unfilled_orders,
)
from src.portfolio.ib_state import (
    IBSnapshot, OpenOrder, Position, UnsupportedPositionError, WorkingOrderError,
)
from src.portfolio.policy import SmartBetaPolicy
from src.portfolio.proposal import (
    ACTION_BUY, ACTION_EXTEND, ACTION_SELL, Trade, TradeProposal, plan_stops,
)
from tests.test_portfolio.ib_stub import StubIB, conid_for
from tests.test_portfolio.policy_factory import make_policy

pytestmark = pytest.mark.unit

ACCOUNT = "U1234567"
# Policy funds in these tests (LSE, USD); XLK and other tickers are held US ETFs.
FUNDS = ("SPY", "VTI", "QQQ", "BAD")


# ────────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────────

def _policy(trail_pct: float = 0.10) -> SmartBetaPolicy:
    return make_policy(name="exec-test", trail=trail_pct, cash_reserve=0.0, tickers=FUNDS)


def _trade(ticker: str, action: str, delta: int, price: float = 100.0,
           current: int = 0) -> Trade:
    return Trade(
        ticker=ticker, action=action,
        current_shares=current, target_shares=max(0, current + delta),
        delta_shares=delta, market_price=price,
        delta_notional=abs(delta) * price,
        est_cost=abs(delta) * price * 0.0004,
        current_weight_pct=0.05, target_weight_pct=0.05, weight_gap_pct=0.0,
    )


def _pos(ticker: str, shares: float, price: float = 100.0, sec_type: str = "STK",
         currency: str = "USD") -> Position:
    return Position(ticker=ticker, conid=conid_for(ticker), shares=shares, avg_cost=price,
                    market_price=price, market_value=shares * price,
                    unrealized_pnl=0.0, daily_pnl=0.0, sec_type=sec_type, currency=currency)


def _order(ticker: str, qty: int, order_type: str = "LMT", action: str = "SELL",
           perm: int = 900) -> OpenOrder:
    return OpenOrder(ticker=ticker, action=action, order_type=order_type, total_qty=qty,
                     filled_qty=0, remaining_qty=qty, limit_price=None, stop_price=None,
                     trailing_percent=10.0 if order_type == "TRAIL" else None, tif="DAY",
                     status="Submitted", order_id=perm, perm_id=perm, client_id=40)


def _snap(positions, cash: float = 50_000.0, account: str = ACCOUNT, orders=()) -> IBSnapshot:
    return IBSnapshot(account=account, timestamp=datetime(2026, 12, 28, 15, 0), nav=200_000,
                      cash=cash, buying_power=cash, gross_position_value=150_000,
                      realized_pnl_reported=0.0, unrealized_pnl_reported=0.0, daily_pnl=0.0,
                      excess_liquidity=cash, available_funds=cash, maint_margin=0.0,
                      init_margin=0.0, positions=tuple(positions), open_orders=tuple(orders))


def _case(trades, cash: float = 50_000.0, reserve: float = 0.0):
    """(proposal, snapshot) for ``trades``; held positions come from current_shares."""
    snap = _snap([_pos(t.ticker, t.current_shares, t.market_price)
                  for t in trades if t.current_shares > 0], cash=cash)
    total = sum(t.delta_notional for t in trades)
    proposal = TradeProposal(
        trades=tuple(trades), turnover_notional=total, turnover_pct_of_nav=0.1,
        total_est_cost=total * 0.0004, investable_nav=100_000, cash_after=cash,
        n_positions_after=len(trades), stop_plan=plan_stops(snap, list(trades)),
        cash_reserve=reserve,
    )
    return proposal, snap


def _live(proposal, snap, ib, tmp_path, policy=None, **kw):
    return execute_proposal(proposal, policy or _policy(), snap, ib=ib, dry_run=False,
                            audit_dir=tmp_path, ack_wait_sec=0.0, expected_account=ACCOUNT,
                            fill_polls=3, fill_poll_sec=0.0, **kw)


def _orders(ib, kind: str = "LMT"):
    return [(c, o) for c, o in ib.place_calls if o.orderType == kind]


# ────────────────────────────────────────────────────────────────
# Dry run
# ────────────────────────────────────────────────────────────────

class TestDryRun:
    def test_no_orders_placed_in_dry_run(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 10),
                                _trade("XLK", ACTION_SELL, -5, current=5)])
        receipt = execute_proposal(proposal, _policy(), snap, ib=ib, dry_run=True,
                                   audit_dir=tmp_path)
        assert ib.place_calls == []
        assert receipt.dry_run is True
        assert len(receipt.results) == 2
        assert [r.ticker for r in receipt.trail_results] == ["SPY"]

    def test_dry_run_without_ib_is_marked_unchecked(self, tmp_path):
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 10)])
        receipt = execute_proposal(proposal, _policy(), snap, ib=None, dry_run=True,
                                   audit_dir=tmp_path)
        assert {r.status for r in receipt.results + receipt.trail_results} == {"DRY_RUN"}
        assert "not checked" in receipt.results[0].message

    def test_dry_run_with_ib_resolves_contracts_but_never_places(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 10, price=400.0)])
        receipt = execute_proposal(proposal, _policy(), snap, ib=ib, dry_run=True,
                                   audit_dir=tmp_path)
        assert ib.lookups == ["SPY"] and ib.place_calls == []
        assert receipt.results[0].limit_price == 402.0
        assert f"conid {conid_for('SPY')}" in receipt.results[0].message


# ────────────────────────────────────────────────────────────────
# Exact payloads
# ────────────────────────────────────────────────────────────────

class TestOrderPayloads:
    def test_buy_of_a_policy_fund_is_a_day_limit_on_lse_by_contract_id(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 25, price=400.0)])
        _live(proposal, snap, ib, tmp_path)
        contract, order = ib.place_calls[0]
        assert (contract.conId, contract.exchange) == (conid_for("SPY"), "LSEETF")
        assert (order.action, order.totalQuantity, order.orderType) == ("BUY", 25, "LMT")
        assert order.lmtPrice == 402.0  # 400 * 1.005, on a 0.01 tick
        assert (order.tif, order.account) == ("DAY", ACCOUNT)

    def test_sell_of_a_held_us_etf_routes_smart_by_its_contract_id(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("XLK", ACTION_SELL, -30, price=200.0, current=30)])
        _live(proposal, snap, ib, tmp_path)
        contract, order = ib.place_calls[0]
        assert (contract.conId, contract.exchange) == (conid_for("XLK"), "SMART")
        assert (order.action, order.totalQuantity, order.orderType) == ("SELL", 30, "LMT")
        assert order.lmtPrice == 199.0  # 200 * 0.995
        assert (order.tif, order.account) == ("DAY", ACCOUNT)

    def test_extend_buys_the_delta_only(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("VTI", ACTION_EXTEND, 25, price=200.0, current=100)])
        _live(proposal, snap, ib, tmp_path)
        _, order = ib.place_calls[0]
        assert (order.action, order.totalQuantity) == ("BUY", 25)


class TestLimitPrice:
    @pytest.mark.parametrize("ref,side,tick,expected", [
        (400.0, "BUY", 0.01, 402.0),
        (200.0, "SELL", 0.01, 199.0),
        (101.23, "BUY", 0.05, 101.70),   # 101.736 rounds DOWN to the tick
        (101.23, "SELL", 0.05, 100.75),  # 100.724 rounds UP to the tick
        (7.777, "BUY", 0.001, 7.815),
    ])
    def test_known_answers_round_toward_the_reference(self, ref, side, tick, expected):
        assert limit_price(ref, side, 50.0, tick) == pytest.approx(expected, abs=1e-9)

    def test_rejects_a_non_positive_reference(self):
        with pytest.raises(ValueError):
            limit_price(0.0, "BUY", 50.0, 0.01)


# ────────────────────────────────────────────────────────────────
# Contracts by identity
# ────────────────────────────────────────────────────────────────

class TestContracts:
    def test_wrong_isin_stops_the_run_before_any_order(self, tmp_path):
        ib = StubIB(registry={"SPY": {"isin": "IE00BADBADBA1"}})
        proposal, snap = _case([_trade("XLK", ACTION_SELL, -5, current=5),
                                _trade("SPY", ACTION_BUY, 10)])
        with pytest.raises(ContractResolutionError, match="ISIN"):
            _live(proposal, snap, ib, tmp_path)
        assert ib.place_calls == []

    def test_sterling_line_is_not_found_as_usd(self, tmp_path):
        """LSE 'ACWI' and 'ACWD' share an ISIN; only the USD line may trade."""
        ib = StubIB(registry={"SPY": {"currency": "GBP"}})
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 10)])
        with pytest.raises(ContractResolutionError, match="0 contracts"):
            _live(proposal, snap, ib, tmp_path)
        assert ib.place_calls == []

    def test_held_policy_fund_must_be_the_held_contract(self, tmp_path):
        ib = StubIB(registry={"VTI": {"conid": 99}})
        proposal, snap = _case([_trade("VTI", ACTION_EXTEND, 5, current=100)])
        with pytest.raises(ContractResolutionError, match="not the held position"):
            _live(proposal, snap, ib, tmp_path)

    def test_buy_of_a_ticker_outside_the_policy_is_refused(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("ARKK", ACTION_BUY, 10)])
        with pytest.raises(ContractResolutionError, match="not a policy fund"):
            _live(proposal, snap, ib, tmp_path)
        assert ib.place_calls == []


# ────────────────────────────────────────────────────────────────
# Sells before buys; buys need confirmed cash
# ────────────────────────────────────────────────────────────────

class TestSellsBeforeBuys:
    def test_buys_wait_for_the_sales_and_go_once_they_fill(self, tmp_path):
        ib = StubIB()
        trades = [_trade("SPY", ACTION_BUY, 100, price=100.0),
                  _trade("XLK", ACTION_SELL, -100, price=100.0, current=100)]
        proposal, snap = _case(trades, cash=500.0)
        receipt = _live(proposal, snap, ib, tmp_path)
        places = [e for e in ib.events if e[0] == "place"]
        assert places == [("place", "XLK", "SELL", 100, "LMT"),
                          ("place", "SPY", "BUY", 100, "LMT"),
                          ("place", "SPY", "SELL", 100, "TRAIL")]
        assert receipt.results[0].filled_qty == 100 and receipt.errors == ()

    def test_unfilled_sale_means_no_buy_is_sent(self, tmp_path):
        ib = StubIB(unfilled={("XLK", "SELL")})
        trades = [_trade("SPY", ACTION_BUY, 100, price=100.0),
                  _trade("XLK", ACTION_SELL, -100, price=100.0, current=100)]
        proposal, snap = _case(trades, cash=500.0)
        receipt = _live(proposal, snap, ib, tmp_path)
        assert [e for e in ib.events if e[0] == "place"] == [("place", "XLK", "SELL", 100, "LMT")]
        spy = next(r for r in receipt.results if r.ticker == "SPY")
        assert spy.status == "ERROR" and "skipped" in spy.message
        assert any("buys skipped" in e for e in receipt.errors)

    def test_buys_respect_the_proposal_reserve(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 10, price=100.0)],
                               cash=2_000.0, reserve=1_500.0)
        receipt = _live(proposal, snap, ib, tmp_path)
        assert ib.place_calls == []  # 10 x 100.5 + cost + 1,500 > 2,000
        assert any("reserve" in e for e in receipt.errors)


# ────────────────────────────────────────────────────────────────
# Send-time guards — each raises before any order
# ────────────────────────────────────────────────────────────────

class TestSendGuards:
    def test_second_send_of_the_same_proposal_is_refused(self, tmp_path):
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 10)])
        _live(proposal, snap, StubIB(), tmp_path)
        ib = StubIB()
        with pytest.raises(DuplicateSendError, match="already sent today"):
            _live(proposal, snap, ib, tmp_path)
        assert ib.place_calls == []

    def test_a_dry_run_does_not_count_as_a_send(self, tmp_path):
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 10)])
        execute_proposal(proposal, _policy(), snap, dry_run=True, audit_dir=tmp_path)
        ib = StubIB()
        _live(proposal, snap, ib, tmp_path)
        assert len(_orders(ib)) == 1

    def test_changed_position_makes_the_proposal_stale(self, tmp_path):
        proposal, _ = _case([_trade("XLK", ACTION_SELL, -30, current=30)])
        ib = StubIB()
        with pytest.raises(StaleProposalError, match="XLK: holds 20"):
            _live(proposal, _snap([_pos("XLK", 20)]), ib, tmp_path)
        assert ib.place_calls == []

    def test_new_position_makes_the_proposal_stale(self, tmp_path):
        proposal, _ = _case([_trade("SPY", ACTION_BUY, 10)])
        with pytest.raises(StaleProposalError, match="IWM: holds 7"):
            _live(proposal, _snap([_pos("IWM", 7)]), StubIB(), tmp_path)

    def test_other_account_is_refused(self, tmp_path):
        proposal, _ = _case([_trade("SPY", ACTION_BUY, 10)])
        ib = StubIB()
        with pytest.raises(AccountMismatchError):
            _live(proposal, _snap([], account="U9999999"), ib, tmp_path)
        assert ib.place_calls == []

    def test_live_needs_an_ib_client_and_an_account(self, tmp_path):
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 10)])
        with pytest.raises(ValueError, match="ib client is required"):
            execute_proposal(proposal, _policy(), snap, ib=None, dry_run=False,
                             audit_dir=tmp_path, expected_account=ACCOUNT)
        with pytest.raises(ValueError, match="expected_account"):
            execute_proposal(proposal, _policy(), snap, ib=StubIB(), dry_run=False,
                             audit_dir=tmp_path)

    def test_an_option_position_halts_the_send(self, tmp_path):
        proposal, _ = _case([_trade("SPY", ACTION_BUY, 10)])
        snap = _snap([_pos("AAPL", 1, sec_type="OPT")])
        ib = StubIB()
        with pytest.raises(UnsupportedPositionError, match="AAPL"):
            _live(proposal, snap, ib, tmp_path)
        assert ib.place_calls == []

    def test_a_pence_quoted_position_halts_the_send(self, tmp_path):
        """Its proceeds would count ~100x too high as USD cash."""
        proposal, _ = _case([_trade("SPY", ACTION_BUY, 10)])
        with pytest.raises(UnsupportedPositionError, match="GBP"):
            _live(proposal, _snap([_pos("VUSA", 10, currency="GBP")]), StubIB(), tmp_path)

    def test_a_resting_limit_order_halts_the_send(self, tmp_path):
        """A sale still working from an earlier send would be sold twice."""
        proposal, _ = _case([_trade("XLK", ACTION_SELL, -99, current=100)])
        snap = _snap([_pos("XLK", 100)], orders=[_order("XLK", 100)])
        ib = StubIB()
        with pytest.raises(WorkingOrderError, match="LMT SELL 100 XLK"):
            _live(proposal, snap, ib, tmp_path)
        assert ib.place_calls == []

    def test_a_stop_the_proposal_did_not_see_makes_it_stale(self, tmp_path):
        proposal, _ = _case([_trade("XLK", ACTION_SELL, -30, current=30)])
        snap = _snap([_pos("XLK", 30)], orders=[_order("XLK", 30, "TRAIL", perm=4)])
        with pytest.raises(StaleProposalError, match=r"XLK: open stops \[4\]"):
            _live(proposal, snap, StubIB(), tmp_path)

    def test_a_changed_short_makes_the_proposal_stale(self, tmp_path):
        proposal, _ = _case([_trade("SPY", ACTION_BUY, 10)])
        with pytest.raises(StaleProposalError, match="EWH: short 5"):
            _live(proposal, _snap([_pos("EWH", -5)]), StubIB(), tmp_path)

    def test_a_ui_rerun_during_the_send_does_not_stop_it(self, tmp_path):
        """Streamlit raises a BaseException from widget calls on a click."""
        class _Rerun(BaseException):
            pass

        def _cb(step, total, msg):
            raise _Rerun()

        ib = StubIB()
        proposal, snap = _case([_trade("XLK", ACTION_SELL, -5, current=5),
                                _trade("SPY", ACTION_BUY, 10)])
        _live(proposal, snap, ib, tmp_path, progress_callback=_cb)
        assert [e[1] for e in ib.events if e[0] == "place" and e[4] == "LMT"] == ["XLK", "SPY"]


# ────────────────────────────────────────────────────────────────
# Retry: the unfilled remainder only
# ────────────────────────────────────────────────────────────────

def _dead_row(filled, status="Cancelled", **kw) -> OrderResult:
    base = dict(ticker="XLK", action=ACTION_SELL, order_kind="LMT", shares=100,
                limit_or_trail_pct=None, order_id=7, status=status, message="",
                timestamp="2026-12-28T15:00:00", filled_qty=filled, limit_price=199.0,
                conid=conid_for("XLK"), exchange="SMART", min_tick=0.01, account=ACCOUNT)
    return OrderResult(**{**base, **kw})


def _receipt(*rows, started="2026-12-28T15:00:00") -> ExecutionReceipt:
    return ExecutionReceipt(started_at=started, finished_at=started, dry_run=False,
                            n_trades=len(rows), results=tuple(rows), trail_results=())


REF = {"XLK": SimpleNamespace(market_price=200.0), "SPY": SimpleNamespace(market_price=100.0)}
TODAY = "2026-12-28"


def _retry(receipt, ib, tmp_path, snap=None, **kw):
    snap = snap if snap is not None else _snap([_pos("XLK", 100)])
    kw.setdefault("today", TODAY)
    return retry_unfilled_orders(receipt, REF, ib, snap, dry_run=False, audit_dir=tmp_path,
                                 ack_wait_sec=0.0, expected_account=ACCOUNT, **kw)


def _fp(receipt):
    return replace(receipt, fingerprint="abc123")


class TestRetry:
    def test_partial_fill_retries_only_the_remainder(self, tmp_path):
        ib = StubIB()
        _retry(_fp(_receipt(_dead_row(60))), ib, tmp_path, snap=_snap([_pos("XLK", 40)]))
        contract, order = ib.place_calls[0]
        assert (contract.conId, contract.exchange) == (conid_for("XLK"), "SMART")
        assert (order.action, order.totalQuantity, order.lmtPrice) == ("SELL", 40, 199.0)
        assert (order.tif, order.account) == ("DAY", ACCOUNT)

    def test_unknown_fill_is_refused(self, tmp_path):
        ib = StubIB()
        out = _retry(_fp(_receipt(_dead_row(None))), ib, tmp_path)
        assert ib.place_calls == []
        assert out.results[0].status == "ERROR" and "unknown" in out.results[0].message

    def test_fully_filled_order_is_not_retried(self, tmp_path):
        ib = StubIB()
        _retry(_fp(_receipt(_dead_row(100, status="Filled (partial)"))), ib, tmp_path)
        assert ib.place_calls == []

    def test_a_receipt_from_another_day_is_refused(self, tmp_path):
        with pytest.raises(StaleProposalError, match="only today's fills"):
            _retry(_fp(_receipt(_dead_row(0))), StubIB(), tmp_path, today="2026-12-29")

    def test_a_second_retry_of_the_same_send_is_refused(self, tmp_path):
        rec = _fp(_receipt(_dead_row(0)))
        _retry(rec, StubIB(), tmp_path)
        ib = StubIB()
        with pytest.raises(DuplicateSendError, match="already went"):
            _retry(rec, ib, tmp_path)
        assert ib.place_calls == []

    def test_a_retry_that_sent_nothing_does_not_use_up_the_retry(self, tmp_path):
        rec = _fp(_receipt(_dead_row(None), _dead_row(0, ticker="SPY", action=ACTION_BUY,
                                                      conid=conid_for("SPY"))))
        first = _retry(replace(rec, results=rec.results[:1]), StubIB(), tmp_path)
        assert first.results[0].status == "ERROR"  # fill unknown: nothing placed
        ib = StubIB()
        _retry(replace(rec, results=(_dead_row(0),)), ib, tmp_path)
        assert len(ib.place_calls) == 1

    def test_an_older_send_cannot_be_retried_after_a_newer_one(self, tmp_path):
        (tmp_path / "execution_20261228_160000.jsonl").write_text(json.dumps(
            {"record": "header", "dry_run": False, "started_at": "2026-12-28T16:00:00",
             "fingerprint": "newer"}) + "\n")
        ib = StubIB()
        with pytest.raises(StaleProposalError, match="later send"):
            _retry(_fp(_receipt(_dead_row(0))), ib, tmp_path)
        assert ib.place_calls == []

    def test_a_sale_above_the_shares_held_now_is_refused(self, tmp_path):
        """The account was rebuilt and re-sent since: retrying would go short."""
        ib = StubIB()
        out = _retry(_fp(_receipt(_dead_row(0))), ib, tmp_path, snap=_snap([_pos("XLK", 30)]))
        assert ib.place_calls == []
        assert "exceed the 30 shares" in out.results[0].message

    def test_a_buy_the_cash_no_longer_covers_is_refused(self, tmp_path):
        row = _dead_row(0, ticker="SPY", action=ACTION_BUY, conid=conid_for("SPY"),
                        exchange="LSEETF")
        rec = replace(_fp(_receipt(row)), cash_reserve=1_000.0)
        ib = StubIB()
        out = _retry(rec, ib, tmp_path, snap=_snap([], cash=10_000.0))
        assert ib.place_calls == []  # 100 x 100.5 + cost + 1,000 > 10,000
        assert "cash now" in out.results[0].message

    def test_a_working_order_blocks_the_retry(self, tmp_path):
        snap = _snap([_pos("XLK", 100)], orders=[_order("XLK", 100)])
        with pytest.raises(WorkingOrderError):
            _retry(_fp(_receipt(_dead_row(0))), StubIB(), tmp_path, snap=snap)

    @pytest.mark.parametrize("position, match", [
        (_pos("AAPL", 1, sec_type="OPT"), "AAPL"), (_pos("VUSA", 10, currency="GBP"), "GBP")])
    def test_an_untradable_position_blocks_the_retry(self, tmp_path, position, match):
        ib = StubIB()
        with pytest.raises(UnsupportedPositionError, match=match):
            _retry(_fp(_receipt(_dead_row(0))), ib, tmp_path,
                   snap=_snap([_pos("XLK", 100), position]))
        assert ib.place_calls == []

    def test_refresh_records_zero_fills_as_known(self, monkeypatch):
        import src.portfolio.execution as ex
        monkeypatch.setattr(ex, "poll_order_statuses", lambda rec, ib: [
            {"live_status": "Gone (cancelled/rejected)", "filled_qty": 0,
             "avg_fill_price": None, "commission": None}])
        out = refresh_receipt_from_ib(_receipt(_dead_row(None, status="Submitted")), ib=None)
        assert out.results[0].filled_qty == 0
        assert out.results[0].status == "Gone (cancelled/rejected)"


# ────────────────────────────────────────────────────────────────
# Trailing stops (a policy with a stop; the live policy has none)
# ────────────────────────────────────────────────────────────────

class TestTrailAttachment:
    def test_trail_after_buy_covers_the_new_position(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 50)])
        _live(proposal, snap, ib, tmp_path, policy=_policy(trail_pct=0.15))
        contract, order = _orders(ib, "TRAIL")[0]
        assert (contract.conId, contract.exchange) == (conid_for("SPY"), "LSEETF")
        assert (order.action, order.totalQuantity, order.tif) == ("SELL", 50, "GTC")
        assert order.trailingPercent == pytest.approx(15.0)  # IB's whole-percent form
        assert order.account == ACCOUNT

    def test_trail_covers_new_shares_only_on_extend(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("VTI", ACTION_EXTEND, 25, price=200.0, current=100)])
        _live(proposal, snap, ib, tmp_path)
        assert _orders(ib, "TRAIL")[0][1].totalQuantity == 25

    def test_no_trail_on_sell_and_none_when_disabled(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("XLK", ACTION_SELL, -30, current=30),
                                _trade("SPY", ACTION_BUY, 10)])
        receipt = _live(proposal, snap, ib, tmp_path, attach_trailing_stops=False)
        assert _orders(ib, "TRAIL") == [] and receipt.trail_results == ()


# ────────────────────────────────────────────────────────────────
# Ordering, errors, audit
# ────────────────────────────────────────────────────────────────

class TestExecutionOrder:
    def test_sell_extend_buy_ordering(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("QQQ", ACTION_BUY, 10),
                                _trade("XLK", ACTION_SELL, -5, current=5),
                                _trade("VTI", ACTION_EXTEND, 3, current=100)])
        _live(proposal, snap, ib, tmp_path)
        tickers = [e[1] for e in ib.events if e[0] == "place" and e[4] == "LMT"]
        assert tickers == ["XLK", "VTI", "QQQ"]


class TestErrorHandling:
    def test_error_on_one_ticker_does_not_abort_others(self, tmp_path):
        ib = StubIB(fail_on={"BAD"})
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 10), _trade("BAD", ACTION_BUY, 5),
                                _trade("VTI", ACTION_BUY, 20)])
        receipt = _live(proposal, snap, ib, tmp_path)
        statuses = {r.ticker: r.status for r in receipt.results}
        assert statuses == {"SPY": "Filled", "VTI": "Filled", "BAD": "ERROR"}


class TestAuditLog:
    def test_header_then_one_line_per_order(self, tmp_path):
        ib = StubIB()
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 10),
                                _trade("XLK", ACTION_SELL, -5, current=5)])
        receipt = _live(proposal, snap, ib, tmp_path)
        lines = [json.loads(x) for x in Path(receipt.audit_log_path).read_text().splitlines()]
        header, rows = lines[0], lines[1:]
        assert header["record"] == "header" and header["dry_run"] is False
        assert (header["account"], header["fingerprint"]) == (ACCOUNT, receipt.fingerprint)
        assert sorted(r["action"] for r in rows) == [ACTION_BUY, ACTION_SELL, "TRAIL"]

    def test_receipt_reloads_from_the_audit_file(self, tmp_path):
        from src.portfolio.execution import load_receipt_from_audit
        proposal, snap = _case([_trade("SPY", ACTION_BUY, 10)])
        receipt = _live(proposal, snap, StubIB(), tmp_path)
        again = load_receipt_from_audit(Path(receipt.audit_log_path))
        assert again.dry_run is False and again.fingerprint == receipt.fingerprint
        assert [r.conid for r in again.results] == [conid_for("SPY")]
