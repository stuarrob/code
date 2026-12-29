"""Steps 4 and 6 of the applet, driven headless (Streamlit AppTest). No gateway, no orders.

Pins the app-side guards that act before the order path does:
  - a dry-run preview from an earlier proposal is discarded, and Apply goes with it;
  - once a proposal is sent, Apply stays disabled for it;
  - no proposal is built while an order is working or a position is not tradable;
  - the target banner shows the port and account of the Step 1 snapshot.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.portfolio.execution import execute_proposal, proposal_fingerprint
from src.portfolio.ib_state import IBSnapshot, OpenOrder, Position
from src.portfolio.policy import load_policy
from src.portfolio.proposal import propose_trades
from src.portfolio.strategy import checked_snapshot, target_weights

pytestmark = pytest.mark.integration

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _state(tmp_path):
    positions = (
        Position(ticker="VTI", conid=11, shares=300, avg_cost=300.0, market_price=300.0,
                 market_value=90_000.0, unrealized_pnl=0.0, daily_pnl=0.0),
    )
    snap = IBSnapshot(account="U0000000", timestamp=datetime.now(timezone.utc),
                      nav=226_000.0, cash=136_000.0, buying_power=136_000.0,
                      gross_position_value=90_000.0, realized_pnl_reported=0.0,
                      unrealized_pnl_reported=0.0, daily_pnl=0.0, excess_liquidity=136_000.0,
                      available_funds=136_000.0, maint_margin=0.0, init_margin=0.0,
                      positions=positions, open_orders=())
    policy = load_policy()
    weights = target_weights(policy)
    prices = pd.DataFrame({"IWMO": [70.0], "IWQU": [80.0], "IWVL": [60.0]},
                          index=[pd.Timestamp("2026-12-24")])
    proposal = propose_trades(checked_snapshot(snap), weights, 0.0, policy,
                              prices=prices)
    dry = execute_proposal(proposal, policy, snap, dry_run=True, audit_dir=tmp_path)
    return snap, weights, proposal, dry


def _run(tmp_path, port=4002, **overrides):
    from streamlit.testing.v1 import AppTest
    snap, weights, proposal, dry = _state(tmp_path)
    at = AppTest.from_file(APP, default_timeout=120)
    state = {"ib_snapshot": snap, "ib_target": ("127.0.0.1", port),
             "target_weights": weights, "proposed_trades": proposal, "dry_receipt": dry}
    state.update(overrides)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at, proposal, dry


def _apply_buttons(at):
    return [b for b in at.button if b.label == "APPLY TO IBKR"]


def test_target_banner_uses_the_step1_port_and_account(tmp_path):
    at, _, _ = _run(tmp_path, port=4002)
    text = " ".join(e.value for e in at.error)  # always red (safety rule 1)
    assert "127.0.0.1:4002" in text and "U0000000" in text


def test_preview_of_an_earlier_proposal_is_discarded_with_apply(tmp_path):
    snap, weights, proposal, dry = _state(tmp_path)
    stale = replace(dry, fingerprint="not-this-proposal")
    at, _, _ = _run(tmp_path, dry_receipt=stale)
    assert _apply_buttons(at) == []
    assert any("earlier proposal" in w.value for w in at.warning)


GATES_TICKED = {"apply_gate_readonly_off": True, "apply_gate_confirmed": True,
                "apply_gate_queue_open": True}


def test_apply_is_enabled_with_the_gates_ticked(tmp_path):
    """Control for the next test: the gates alone enable Apply."""
    at, _, _ = _run(tmp_path, **GATES_TICKED)
    (button,) = _apply_buttons(at)
    assert not button.disabled


def test_apply_is_disabled_once_the_proposal_was_sent(tmp_path):
    snap, weights, proposal, dry = _state(tmp_path)
    at, _, _ = _run(tmp_path, sent_fingerprint=proposal_fingerprint(proposal), **GATES_TICKED)
    (button,) = _apply_buttons(at)
    assert button.disabled
    assert any("has been sent" in i.value for i in at.info)


def test_a_working_order_does_not_stop_the_monitor_tabs_rendering(tmp_path):
    """Orders resting after a send: the page must still reach Steps 6-7."""
    snap, weights, proposal, dry = _state(tmp_path)
    resting = OpenOrder(ticker="VTI", action="SELL", order_type="LMT", total_qty=300,
                        filled_qty=0, remaining_qty=300, limit_price=298.5, stop_price=None,
                        trailing_percent=None, tif="DAY", status="Submitted", order_id=9,
                        perm_id=9, client_id=40)
    at, _, _ = _run(tmp_path, ib_snapshot=replace(snap, open_orders=(resting,)))
    headers = [h.value for h in at.header]
    assert any("Step 6" in h for h in headers) and any("Step 7" in h for h in headers)


@pytest.mark.parametrize("case, match", [("order", "LMT SELL 300 VTI"), ("position", "AAPL")])
def test_no_proposal_is_built_on_an_account_unfit_to_trade(tmp_path, case, match):
    """Step 4 halts on a working order or an option position, before the send does."""
    snap, *_ = _state(tmp_path)
    if case == "order":
        snap = replace(snap, open_orders=(OpenOrder(
            ticker="VTI", action="SELL", order_type="LMT", total_qty=300, filled_qty=0,
            remaining_qty=300, limit_price=298.5, stop_price=None, trailing_percent=None,
            tif="DAY", status="Submitted", order_id=9, perm_id=9, client_id=40),))
    else:
        option = replace(snap.positions[0], ticker="AAPL", conid=12, sec_type="OPT")
        snap = replace(snap, positions=snap.positions + (option,))
    at, _, _ = _run(tmp_path, ib_snapshot=snap, proposed_trades=None, dry_receipt=None)
    (button,) = [b for b in at.button if b.label == "Generate proposal"]
    button.click().run()
    assert any("Proposal generation failed" in e.value and match in e.value for e in at.error)
    assert at.session_state["proposed_trades"] is None
