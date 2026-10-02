"""Execute a TradeProposal against a live IB account.

**Safety-critical.** This module is the only path that places real
orders. Every code change here requires explicit unit tests
(CLAUDE.md rule).

Design:
- **Dry-run by default.** `execute_proposal(..., dry_run=True)` walks
  the proposal, constructs the exact order payloads, writes the audit
  log — but does NOT call `ib.placeOrder`. Use this to smoke-test the
  Apply flow without risking capital.
- **Two-key safety in the UI.** The Streamlit tab requires an explicit
  "IB Gateway Read-Only API is OFF" checkbox AND an explicit
  "I understand this places real orders" checkbox before the Apply
  button is enabled. This module trusts its `dry_run` argument — the
  UI is responsible for setting it to False only under the two-key
  condition.
- **Audit log always.** Every attempted trade (dry or live) is written
  to JSONL under `~/trade_data/ETFTrader/execution_log/`. One line per
  trade, one line per trailing-stop attachment.
- **Trailing stops on BUY / EXTEND only.** For a BUY, TRAIL covers the
  full new position. For an EXTEND, TRAIL covers only the new shares —
  existing TRAILs on the pre-existing position are not touched. A stop is
  attached only when the buy was accepted.
- **Long-only (2026-09-15).** Sells used to leave their stops in place, so
  67 funds carried more stop shares than were held and three stops fired
  into shorts. Now: the proposal's stop plan is re-validated before any
  order; stops that would exceed post-trade holdings are cancelled FIRST,
  each confirmed, by the API client that placed them; a sell whose stop
  could not be cancelled is skipped; a sell that dies has its protection
  restored; shorts are covered with no stop attached.
- **Market orders.** For ETFs the spread is typically tight; the simple
  choice keeps the code auditable. Limit-order flavour is left as a
  future enhancement.

Not in scope for this module:
- Sizing decisions (that's `proposal.py`).
- LLM commentary (that's `explain.py`).
- Position reconciliation post-fill (that's `ib_state.py` on next snapshot).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Protocol

try:
    from src.utils.logging_config import get_logger
    logger = get_logger(__name__)
except ModuleNotFoundError:
    import logging
    logger = logging.getLogger(__name__)

from src.portfolio.ib_state import OpenOrder
from src.portfolio.policy import SmartBetaPolicy
from src.portfolio.proposal import (
    ACTION_BUY, ACTION_COVER, ACTION_EXTEND, ACTION_SELL,
    LongOnlyViolation, Trade, TradeProposal, validate_long_only,
)


DEFAULT_AUDIT_DIR = (
    Path.home() / "trade_data" / "ETFTrader" / "execution_log"
)

# Number of seconds to wait after placing an order for IB to report
# an acknowledgement. Kept short so a fail-fast is possible on a bad
# connection.
_ACK_WAIT_SEC = 2.0
# Polls of the order status after a cancel request, each ``ack_wait_sec`` apart,
# before the cancel is declared unconfirmed and the ticker's sells are blocked.
_CANCEL_POLLS = 5

# Sells raise cash, covers close shorts, then buys redeploy.
_ACTION_ORDER = {ACTION_SELL: 0, ACTION_COVER: 1, ACTION_EXTEND: 2, ACTION_BUY: 3}
# Placement statuses meaning the order will never execute.
_DEAD_STATUSES = frozenset({"ERROR", "Inactive", "Cancelled", "ApiCancelled"})
# Statuses confirming a stop cancel (DRY_RUN stands in for a confirmed cancel).
_CANCEL_OK = frozenset({"Cancelled", "ApiCancelled", "DRY_RUN"})
_ORDER_OK = frozenset({"Filled", "Submitted", "PreSubmitted", "DRY_RUN"})


# ────────────────────────────────────────────────────────────────
# Data classes
# ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class OrderResult:
    """The outcome of one placeOrder call.

    For dry-run mode, `status = "DRY_RUN"` and `order_id` is None.
    For a real fill, `status` mirrors IB's orderStatus.status.

    Fill-related fields (`fill_price`, `filled_qty`, `commission`,
    `cancel_reason`) are populated by `enrich_receipt_with_fills` after
    execution completes — they are None immediately post-placement.
    """
    ticker: str
    action: str          # BUY / SELL / EXTEND
    order_kind: str      # MKT / TRAIL
    shares: int
    limit_or_trail_pct: Optional[float]  # None for MKT, decimal for TRAIL
    order_id: Optional[int]
    status: str
    message: str
    timestamp: str
    fill_price: Optional[float] = None
    filled_qty: Optional[int] = None
    commission: Optional[float] = None
    cancel_reason: Optional[str] = None


@dataclass(frozen=True)
class ExecutionReceipt:
    """Full record of an execution attempt.

    Attributes:
        started_at: ISO timestamp when execute_proposal began.
        finished_at: ISO timestamp when the last order returned.
        dry_run: True if no orders actually went to IB.
        n_trades: number of Trade rows in the input proposal.
        results: per-trade result rows (main orders).
        trail_results: per-BUY/EXTEND trailing-stop results.
        errors: strings for any exceptions caught during placement.
        audit_log_path: where the JSONL log was written.
    """
    started_at: str
    finished_at: str
    dry_run: bool
    n_trades: int
    results: tuple[OrderResult, ...]
    trail_results: tuple[OrderResult, ...]
    errors: tuple[str, ...] = field(default_factory=tuple)
    audit_log_path: Optional[str] = None
    cancel_results: tuple[OrderResult, ...] = field(default_factory=tuple)

    @property
    def n_ok(self) -> int:
        orders = sum(
            1 for r in list(self.results) + list(self.trail_results)
            if r.status in _ORDER_OK
        )
        return orders + sum(1 for r in self.cancel_results if r.status in _CANCEL_OK)

    @property
    def n_failed(self) -> int:
        total = len(self.results) + len(self.trail_results) + len(self.cancel_results)
        return total - self.n_ok


# ────────────────────────────────────────────────────────────────
# IB client interface (dependency injection point for testing)
# ────────────────────────────────────────────────────────────────

class IBExecutor(Protocol):
    """Minimal surface for placing orders. `ib_insync.IB` satisfies this.

    Kept as a Protocol so tests can pass a mock/stub without depending
    on the real IB Gateway being up.
    """
    def qualifyContracts(self, *contracts) -> None: ...
    def placeOrder(self, contract, order): ...
    def sleep(self, seconds: float) -> None: ...


# ────────────────────────────────────────────────────────────────
# Main entry point
# ────────────────────────────────────────────────────────────────

def execute_proposal(
    proposal: TradeProposal,
    policy: SmartBetaPolicy,
    ib: Optional[IBExecutor] = None,
    dry_run: bool = True,
    audit_dir: Path = DEFAULT_AUDIT_DIR,
    attach_trailing_stops: Optional[bool] = None,
    ack_wait_sec: float = _ACK_WAIT_SEC,
    progress_callback: Optional[callable] = None,
    client_connector: Optional[Callable[[int], IBExecutor]] = None,
) -> ExecutionReceipt:
    """Walk the proposal, place orders, attach trailing stops, log everything.

    Phases: (1) cancel the stops the proposal's stop plan marks for
    cancellation, each confirmed; (2) market orders — sells, covers, extends,
    buys — with a stop after each accepted buy; (3) restore protection where a
    sell died or a cancel only partly succeeded; (4) re-cover shares whose stop
    was cancelled.

    Args:
        proposal: the ground-truth trade blotter from `propose_trades`.
        policy: for `trailing_stop_pct`.
        ib: an ib_insync `IB` client (or test stub). Required if
            `dry_run=False`.
        dry_run: if True, construct payloads and log them but do NOT
            call `ib.placeOrder`. Default True for safety.
        audit_dir: where to write the JSONL log.
        attach_trailing_stops: if True, follow every BUY and EXTEND with
            a TRAIL order covering the new shares. Defaults to
            ``policy.trailing_stop_pct > 0``; a policy with no stop attaches
            none and the stop plan cancels every existing one.
        ack_wait_sec: seconds to sleep after each order to allow IB to
            report an ack.
        client_connector: returns a write connection for an API client id.
            Needed to cancel stops placed by other client ids; defaults to
            ``ib`` for every id, which can cancel only ``ib``'s own orders.

    Returns:
        ExecutionReceipt with per-trade results.

    Raises:
        ValueError: live mode without an IB client.
        LongOnlyViolation: the proposal could leave the account short. Raised
            before any order is cancelled or placed.

    Never raises on individual order failure — errors are captured and
    the walk continues.
    """
    if not dry_run and ib is None:
        raise ValueError("ib client is required when dry_run=False")
    violations = validate_long_only(proposal)
    if violations:
        raise LongOnlyViolation(
            "refusing to execute — the proposal could leave the account short: "
            + "; ".join(violations)
        )
    connector = client_connector or (lambda _client_id: ib)
    if attach_trailing_stops is None:
        attach_trailing_stops = policy.trailing_stop_pct > 0

    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_path = audit_dir / f"execution_{datetime.utcnow():%Y%m%d_%H%M%S}.jsonl"
    audit_log_fh = audit_path.open("w", encoding="utf-8")

    started_at = _now_iso()
    results: list[OrderResult] = []
    trail_results: list[OrderResult] = []
    cancel_results: list[OrderResult] = []
    errors: list[str] = []

    actioned = sorted(proposal.trades, key=lambda t: _ACTION_ORDER[t.action])
    plans = {s.ticker: s for s in proposal.stop_plan}
    cancels = [(s, o) for s in proposal.stop_plan for o in s.cancel_orders]
    total_steps = (
        len(cancels) + len(actioned)
        + sum(1 for t in actioned if attach_trailing_stops and _compute_trail_qty(t) > 0)
        + sum(1 for s in proposal.stop_plan if attach_trailing_stops and s.recover_stop_shares > 0)
    )
    step = 0

    def _progress(message: str) -> None:
        nonlocal step
        step += 1
        if progress_callback:
            try:
                progress_callback(step, total_steps, message)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"progress callback raised: {exc}")

    def _trail(ticker: str, shares: int, why: str) -> None:
        _progress(f"TRAIL {shares} {ticker} @ {policy.trailing_stop_pct:.0%}{why}")
        trail = _place_trailing_stop(
            ticker=ticker, shares=shares, trail_pct=policy.trailing_stop_pct,
            ib=ib, dry_run=dry_run, ack_wait_sec=ack_wait_sec,
        )
        trail_results.append(trail)
        _write_audit(audit_log_fh, trail, None)

    try:
        # 1. Cancel stops that would exceed post-trade holdings, before any sell.
        cancelled_qty: dict[str, int] = {}
        blocked: set[str] = set()
        for plan, order in cancels:
            _progress(f"CANCEL stop {order.open_qty} {plan.ticker}")
            result = _cancel_stop(plan.ticker, order, connector, dry_run, ack_wait_sec)
            cancel_results.append(result)
            _write_audit(audit_log_fh, result, None)
            if result.status in _CANCEL_OK:
                cancelled_qty[plan.ticker] = cancelled_qty.get(plan.ticker, 0) + order.open_qty
            else:
                blocked.add(plan.ticker)
                errors.append(
                    f"{plan.ticker}: {result.message} — sells of {plan.ticker} skipped"
                )

        # 2. Market orders. SELLs, then COVERs, EXTENDs, BUYs.
        restored: set[str] = set()
        for trade in actioned:
            _progress(f"{trade.action} {abs(trade.delta_shares)} {trade.ticker}")
            if trade.ticker in blocked and trade.delta_shares < 0:
                result = _error_result(
                    trade.ticker, trade.action, "MKT", abs(trade.delta_shares),
                    "skipped: an existing stop could not be cancelled, so selling "
                    "could leave stops larger than the shares held",
                )
                results.append(result)
                _write_audit(audit_log_fh, result, trade)
                continue

            result = _place_market_trade(trade, ib, dry_run, ack_wait_sec)
            results.append(result)
            _write_audit(audit_log_fh, result, trade)
            plan = plans[trade.ticker]

            if (trade.action == ACTION_SELL and result.status in _DEAD_STATUSES
                    and cancelled_qty.get(trade.ticker)):
                # The sale did not happen but its stops were cancelled:
                # put the shares still held back under a stop.
                restore = plan.current_shares - (
                    plan.existing_stop_shares - cancelled_qty[trade.ticker]
                )
                if attach_trailing_stops and restore > 0:
                    _trail(trade.ticker, restore, " (sell failed — restoring protection)")
                restored.add(trade.ticker)
                continue

            if (attach_trailing_stops and result.status not in _DEAD_STATUSES
                    and _compute_trail_qty(trade) > 0):
                _trail(trade.ticker, _compute_trail_qty(trade), "")

        # 3. Blocked tickers: restore shares a partial cancel left without a stop.
        for ticker in sorted(blocked):
            plan = plans[ticker]
            restore = plan.current_shares - (
                plan.existing_stop_shares - cancelled_qty.get(ticker, 0)
            )
            if attach_trailing_stops and cancelled_qty.get(ticker) and restore > 0:
                _trail(ticker, restore, " (cancel incomplete — restoring protection)")
            restored.add(ticker)

        # 4. Re-cover shares whose stop was cancelled to fit the new holding.
        for plan in proposal.stop_plan:
            if (attach_trailing_stops and plan.recover_stop_shares > 0
                    and plan.ticker not in restored):
                _trail(plan.ticker, plan.recover_stop_shares, " (re-cover after resize)")

    except Exception as exc:  # noqa: BLE001
        errors.append(f"execute_proposal: unexpected error: {exc}")
        logger.exception("execute_proposal caught unexpected exception")
    finally:
        audit_log_fh.close()

    finished_at = _now_iso()
    return ExecutionReceipt(
        started_at=started_at,
        finished_at=finished_at,
        dry_run=dry_run,
        n_trades=len(proposal.trades),
        results=tuple(results),
        trail_results=tuple(trail_results),
        errors=tuple(errors),
        audit_log_path=str(audit_path),
        cancel_results=tuple(cancel_results),
    )


# ────────────────────────────────────────────────────────────────
# Order placement helpers
# ────────────────────────────────────────────────────────────────

def _place_market_trade(trade: Trade, ib: Optional[IBExecutor],
                        dry_run: bool, ack_wait_sec: float) -> OrderResult:
    """Place a market order. Returns the result row."""
    ib_side = "BUY" if trade.delta_shares > 0 else "SELL"
    shares = abs(int(trade.delta_shares))

    if dry_run:
        return OrderResult(
            ticker=trade.ticker, action=trade.action, order_kind="MKT",
            shares=shares, limit_or_trail_pct=None,
            order_id=None, status="DRY_RUN",
            message=f"DRY_RUN {ib_side} {shares} {trade.ticker} @ MKT",
            timestamp=_now_iso(),
        )

    # Real placement — import ib_insync lazily so unit tests don't need it.
    try:
        from ib_insync import Stock, MarketOrder
    except ImportError as exc:
        return _error_result(trade.ticker, trade.action, "MKT", shares,
                              f"ib_insync not installed: {exc}")

    contract = Stock(trade.ticker, "SMART", "USD")
    try:
        ib.qualifyContracts(contract)
    except Exception as exc:  # noqa: BLE001
        return _error_result(trade.ticker, trade.action, "MKT", shares,
                              f"qualifyContracts failed: {exc}")

    order = MarketOrder(ib_side, shares)
    try:
        trade_obj = ib.placeOrder(contract, order)
        ib.sleep(ack_wait_sec)
        status = trade_obj.orderStatus.status
        order_id = getattr(trade_obj.order, "orderId", None)
        return OrderResult(
            ticker=trade.ticker, action=trade.action, order_kind="MKT",
            shares=shares, limit_or_trail_pct=None,
            order_id=order_id, status=status,
            message=f"{ib_side} {shares} {trade.ticker} @ MKT",
            timestamp=_now_iso(),
        )
    except Exception as exc:  # noqa: BLE001
        return _error_result(trade.ticker, trade.action, "MKT", shares,
                              f"placeOrder failed: {exc}")


def _place_trailing_stop(ticker: str, shares: int, trail_pct: float,
                          ib: Optional[IBExecutor], dry_run: bool,
                          ack_wait_sec: float) -> OrderResult:
    """Attach a TRAIL SELL covering `shares` at `trail_pct` (decimal, e.g. 0.10)."""
    if dry_run:
        return OrderResult(
            ticker=ticker, action="TRAIL", order_kind="TRAIL",
            shares=shares, limit_or_trail_pct=trail_pct,
            order_id=None, status="DRY_RUN",
            message=f"DRY_RUN TRAIL SELL {shares} {ticker} @ {trail_pct:.1%}",
            timestamp=_now_iso(),
        )

    try:
        from ib_insync import Stock, Order
    except ImportError as exc:
        return _error_result(ticker, "TRAIL", "TRAIL", shares,
                              f"ib_insync not installed: {exc}")

    contract = Stock(ticker, "SMART", "USD")
    try:
        ib.qualifyContracts(contract)
    except Exception as exc:  # noqa: BLE001
        return _error_result(ticker, "TRAIL", "TRAIL", shares,
                              f"qualifyContracts failed: {exc}")

    order = Order()
    order.action = "SELL"
    order.totalQuantity = shares
    order.orderType = "TRAIL"
    # IB expects trailing_percent as a whole percent (10 not 0.10).
    order.trailingPercent = float(trail_pct * 100)
    order.tif = "GTC"

    try:
        trade_obj = ib.placeOrder(contract, order)
        ib.sleep(ack_wait_sec)
        status = trade_obj.orderStatus.status
        order_id = getattr(trade_obj.order, "orderId", None)
        return OrderResult(
            ticker=ticker, action="TRAIL", order_kind="TRAIL",
            shares=shares, limit_or_trail_pct=trail_pct,
            order_id=order_id, status=status,
            message=f"TRAIL SELL {shares} {ticker} @ {trail_pct:.1%}",
            timestamp=_now_iso(),
        )
    except Exception as exc:  # noqa: BLE001
        return _error_result(ticker, "TRAIL", "TRAIL", shares,
                              f"placeOrder failed: {exc}")


def _compute_trail_qty(trade: Trade) -> int:
    """Number of shares the new TRAIL should cover.

    For an EXTEND the new TRAIL covers only the new shares — existing TRAILs
    on the prior position are not cancelled or rebased unless the stop plan
    says they exceed the holding.

    - BUY (fresh): cover the full new position (delta = target).
    - EXTEND: cover only the delta shares.
    - SELL: never — no TRAIL is placed on a reducing trade.
    - COVER: never — covering a short ends flat, with nothing to protect.
    """
    if trade.action not in (ACTION_BUY, ACTION_EXTEND) or trade.delta_shares <= 0:
        return 0
    return int(trade.delta_shares)


def _cancel_stop(
    ticker: str,
    order: OpenOrder,
    connector: Callable[[int], IBExecutor],
    dry_run: bool,
    ack_wait_sec: float,
    max_polls: int = _CANCEL_POLLS,
) -> OrderResult:
    """Cancel one existing TRAIL SELL and confirm IB reports it cancelled.

    IB lets an API client cancel only the orders it placed, so the cancel is
    sent on a connection for ``order.client_id`` and matched on ``perm_id``.

    Returns:
        OrderResult with ``order_kind="CANCEL"``; status ``Cancelled`` /
        ``ApiCancelled`` when confirmed, ``DRY_RUN`` in dry-run, else ``ERROR``.
    """
    shares = order.open_qty
    label = (f"CANCEL TRAIL SELL {shares} {ticker} "
             f"(permId {order.perm_id}, client {order.client_id})")

    def _result(status: str, message: str) -> OrderResult:
        return OrderResult(
            ticker=ticker, action="CANCEL", order_kind="CANCEL", shares=shares,
            limit_or_trail_pct=order.trailing_percent, order_id=order.order_id,
            status=status, message=message, timestamp=_now_iso(),
        )

    if dry_run:
        return _result("DRY_RUN", f"DRY_RUN {label}")
    try:
        client = connector(order.client_id)
        working = client.reqOpenOrders()
    except Exception as exc:  # noqa: BLE001
        return _result("ERROR", f"{label}: could not reach client {order.client_id}: {exc}")
    match = next(
        (t for t in working if getattr(t.order, "permId", None) == order.perm_id), None,
    )
    if match is None:
        return _result("ERROR", f"{label}: not found among client "
                                f"{order.client_id}'s open orders")
    try:
        client.cancelOrder(match.order)
    except Exception as exc:  # noqa: BLE001
        return _result("ERROR", f"{label}: cancelOrder failed: {exc}")
    status = ""
    for _ in range(max_polls):
        client.sleep(ack_wait_sec)
        status = match.orderStatus.status
        if status in ("Cancelled", "ApiCancelled"):
            return _result(status, label)
    return _result("ERROR", f"{label}: IB status {status!r} after cancel request")


class ClientConnector:
    """Write connections to IB Gateway, one per API client id, opened on demand.

    Stops on this account were placed over time by several client ids, and IB
    lets a client cancel only its own orders. Pass an instance as
    ``execute_proposal(client_connector=...)`` and call :meth:`close` after.
    """

    def __init__(self, host: str, port: int, primary=None,
                 primary_client_id: Optional[int] = None, timeout: int = 10) -> None:
        self.host, self.port, self.timeout = host, port, timeout
        self._connections: dict[int, object] = {}
        self._opened: set[int] = set()
        if primary is not None and primary_client_id is not None:
            self._connections[primary_client_id] = primary

    def __call__(self, client_id: int):
        if client_id not in self._connections:
            from ib_insync import IB
            conn = IB()
            conn.connect(self.host, self.port, clientId=client_id,
                         readonly=False, timeout=self.timeout)
            self._connections[client_id] = conn
            self._opened.add(client_id)
        return self._connections[client_id]

    def close(self) -> None:
        """Disconnect every connection this connector opened (not the primary)."""
        for client_id in sorted(self._opened):
            try:
                self._connections.pop(client_id).disconnect()
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"ClientConnector: disconnect of client {client_id} raised: {exc}")
        self._opened.clear()


# ────────────────────────────────────────────────────────────────
# Audit log
# ────────────────────────────────────────────────────────────────

def _write_audit(fh, result: OrderResult, trade: Optional[Trade]) -> None:
    payload = asdict(result)
    if trade is not None:
        payload["source_trade"] = {
            "delta_shares": trade.delta_shares,
            "market_price": trade.market_price,
            "delta_notional": trade.delta_notional,
            "target_weight_pct": trade.target_weight_pct,
        }
    fh.write(json.dumps(payload, default=str) + "\n")
    fh.flush()


def _now_iso() -> str:
    return datetime.utcnow().isoformat(timespec="seconds")


def _error_result(ticker: str, action: str, kind: str, shares: int,
                   message: str) -> OrderResult:
    return OrderResult(
        ticker=ticker, action=action, order_kind=kind,
        shares=shares, limit_or_trail_pct=None,
        order_id=None, status="ERROR", message=message,
        timestamp=_now_iso(),
    )


# ────────────────────────────────────────────────────────────────
# Post-execution enrichment: fills, commissions, cancel reasons
# ────────────────────────────────────────────────────────────────

def enrich_receipt_with_fills(
    receipt: ExecutionReceipt,
    ib: IBExecutor,
    wait_sec: float = 3.0,
) -> ExecutionReceipt:
    """Query IB for actual fill data and update the receipt.

    For each OrderResult in the receipt, looks up the matching
    ib.trades() entry by orderId and pulls:
      - fill_price (weighted average across fills)
      - filled_qty (integer share count)
      - commission (sum across fills; USD)
      - cancel_reason (from Trade.log when status is Cancelled)

    Args:
        receipt: the receipt from execute_proposal.
        ib: live ib_insync IB client.
        wait_sec: seconds to sleep first so IB has time to report fills.

    Returns:
        A NEW ExecutionReceipt with enriched OrderResults. The input
        receipt is not mutated (frozen dataclass).
    """
    if receipt.dry_run:
        return receipt
    try:
        ib.sleep(wait_sec)
    except Exception:  # noqa: BLE001
        pass

    try:
        trades = ib.trades()
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"enrich_receipt_with_fills: ib.trades() failed: {exc}")
        return receipt

    by_id = {}
    for t in trades:
        order_id = getattr(t.order, "orderId", None)
        if order_id is None:
            continue
        by_id[order_id] = t

    def _enrich(r: OrderResult) -> OrderResult:
        if r.order_id is None or r.order_id not in by_id:
            return r
        trade = by_id[r.order_id]
        fills = getattr(trade, "fills", []) or []
        filled_qty = 0
        weighted_price_num = 0.0
        commission_total = 0.0
        for f in fills:
            exe = getattr(f, "execution", None)
            cr = getattr(f, "commissionReport", None)
            if exe is not None:
                shares = float(getattr(exe, "shares", 0.0))
                price = float(getattr(exe, "avgPrice", 0.0))
                filled_qty += shares
                weighted_price_num += shares * price
            if cr is not None:
                c = getattr(cr, "commission", 0.0)
                if c and c == c:  # NaN guard
                    commission_total += float(c)

        fill_price = (
            weighted_price_num / filled_qty if filled_qty > 0 else None
        )

        # Cancel reason from the last log entry when status is Cancelled.
        cancel_reason = None
        if r.status.lower().startswith("cancel"):
            log_entries = getattr(trade, "log", []) or []
            if log_entries:
                last = log_entries[-1]
                cancel_reason = str(getattr(last, "message", "")) or None

        # Update status too — orderStatus may have advanced since placement.
        current_status = getattr(
            getattr(trade, "orderStatus", None), "status", r.status
        )

        return OrderResult(
            ticker=r.ticker, action=r.action, order_kind=r.order_kind,
            shares=r.shares, limit_or_trail_pct=r.limit_or_trail_pct,
            order_id=r.order_id,
            status=current_status,
            message=r.message, timestamp=r.timestamp,
            fill_price=fill_price,
            filled_qty=int(filled_qty) if filled_qty > 0 else None,
            commission=commission_total if commission_total > 0 else None,
            cancel_reason=cancel_reason,
        )

    return ExecutionReceipt(
        started_at=receipt.started_at,
        finished_at=receipt.finished_at,
        dry_run=receipt.dry_run,
        n_trades=receipt.n_trades,
        results=tuple(_enrich(r) for r in receipt.results),
        trail_results=tuple(_enrich(r) for r in receipt.trail_results),
        errors=receipt.errors,
        audit_log_path=receipt.audit_log_path,
    )


# ────────────────────────────────────────────────────────────────
# Receipt recovery — rebuild from the audit JSONL on disk
# ────────────────────────────────────────────────────────────────

def load_receipt_from_audit(path: Path) -> ExecutionReceipt:
    """Rebuild an ExecutionReceipt from an audit JSONL written at send time.

    Session state dies on a browser refresh / app restart, but every
    placement is journalled to disk by `_write_audit`. This lets the
    applet's order monitor resume watching a send it did not perform in
    the current session — WITHOUT re-sending anything.

    Args:
        path: an `execution_*.jsonl` file under the audit dir. Each line
            is `asdict(OrderResult)` plus an optional `source_trade` dict
            (ignored here).

    Returns:
        ExecutionReceipt with results/trail_results split on order_kind.
        `dry_run` is True when every row has status DRY_RUN (i.e. the
        file is a preview, not a real send).
    """
    path = Path(path)
    known = {f.name for f in fields(OrderResult)}
    results: list[OrderResult] = []
    trails: list[OrderResult] = []
    cancels: list[OrderResult] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            r = OrderResult(**{k: v for k, v in d.items() if k in known})
            if r.order_kind == "TRAIL":
                trails.append(r)
            elif r.order_kind == "CANCEL":
                cancels.append(r)
            else:
                results.append(r)
    all_rows = results + trails + cancels
    timestamps = sorted(r.timestamp for r in all_rows) if all_rows else []
    return ExecutionReceipt(
        started_at=timestamps[0] if timestamps else "",
        finished_at=timestamps[-1] if timestamps else "",
        dry_run=bool(all_rows) and all(r.status == "DRY_RUN" for r in all_rows),
        n_trades=len(results),
        results=tuple(results),
        trail_results=tuple(trails),
        audit_log_path=str(path),
        cancel_results=tuple(cancels),
    )


def load_reference_prices_from_audit(path: Path) -> dict[str, object]:
    """Rebuild the `{ticker → trade-like}` map the retry pass needs.

    `retry_cancelled_market_orders` only reads `.market_price` off each
    original Trade (as the LMT reference). The audit JSONL stores that
    price per order in `source_trade.market_price`, so after a session
    wipe we can reconstruct a duck-typed stand-in without the original
    proposal. Note the reference is the price AT SEND TIME — for a
    limit order this is safe by construction (a stale-priced SELL LMT
    either fills at market or rests unfilled; it cannot fill badly).

    Returns:
        `{ticker: SimpleNamespace(market_price=float)}` for every row
        in the file that carries a `source_trade` price.
    """
    from types import SimpleNamespace

    path = Path(path)
    out: dict[str, object] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            src = d.get("source_trade") or {}
            px = src.get("market_price")
            ticker = d.get("ticker")
            if ticker and px:
                out[ticker] = SimpleNamespace(market_price=float(px))
    return out


# ────────────────────────────────────────────────────────────────
# Live order monitor — poll from a FRESH (read-only) connection
# ────────────────────────────────────────────────────────────────

def poll_order_statuses(receipt: ExecutionReceipt, ib) -> list[dict]:
    """Live status for every order in `receipt`, from any IB connection.

    Unlike `enrich_receipt_with_fills` (which relies on `ib.trades()` and
    therefore only works on the SAME connection that placed the orders),
    this uses account-wide requests so the applet's monitor panel can
    poll from a fresh read-only connection long after the placing
    session disconnected:

      - `ib.reqAllOpenOrders()`  — working orders across all client IDs
      - `ib.reqExecutions()`     — today's executions account-wide

    Matching key is (order_id, ticker). IB order ids are per-client, but
    within one applet session the (id, symbol) pair is unambiguous.

    Returns:
        One dict per order (main orders then TRAILs) with keys:
        ticker, action, order_kind, shares, order_id, live_status,
        filled_qty, avg_fill_price, commission. `live_status` is one of
        IB's states (Submitted / PreSubmitted / Filled / Inactive / …),
        "Filled (partial)" when executions exist but the order is gone,
        or "Gone (cancelled/rejected)" when neither working nor filled.
    """
    from ib_insync import ExecutionFilter

    open_by_key: dict[tuple, object] = {}
    try:
        for tr in ib.reqAllOpenOrders():
            open_by_key[(tr.order.orderId, tr.contract.symbol)] = tr
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"poll_order_statuses: reqAllOpenOrders failed: {exc}")

    fills_qty: dict[tuple, float] = {}
    fills_notional: dict[tuple, float] = {}
    fills_commission: dict[tuple, float] = {}
    try:
        for f in ib.reqExecutions(ExecutionFilter()):
            key = (f.execution.orderId, f.contract.symbol)
            qty = float(f.execution.shares)
            fills_qty[key] = fills_qty.get(key, 0.0) + qty
            fills_notional[key] = (
                fills_notional.get(key, 0.0) + qty * float(f.execution.price)
            )
            comm = getattr(getattr(f, "commissionReport", None),
                           "commission", None)
            if comm:
                fills_commission[key] = (
                    fills_commission.get(key, 0.0) + float(comm)
                )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"poll_order_statuses: reqExecutions failed: {exc}")

    rows: list[dict] = []
    for r in list(receipt.results) + list(receipt.trail_results):
        row = {
            "ticker": r.ticker, "action": r.action,
            "order_kind": r.order_kind, "shares": r.shares,
            "order_id": r.order_id,
            "live_status": r.status,       # fallback: status at placement
            "filled_qty": 0, "avg_fill_price": None, "commission": None,
        }
        if r.order_id is None:            # ERROR / DRY_RUN rows
            rows.append(row)
            continue
        key = (r.order_id, r.ticker)
        qty = fills_qty.get(key, 0.0)
        if qty > 0:
            row["filled_qty"] = int(qty)
            row["avg_fill_price"] = fills_notional[key] / qty
            row["commission"] = fills_commission.get(key)
        if qty >= r.shares > 0:
            row["live_status"] = "Filled"
        elif key in open_by_key:
            tr = open_by_key[key]
            row["live_status"] = tr.orderStatus.status or "Submitted"
            row["filled_qty"] = int(tr.orderStatus.filled or qty)
        elif qty > 0:
            row["live_status"] = "Filled (partial)"
        elif r.status in ("Cancelled", "Inactive", "ApiCancelled"):
            row["live_status"] = r.status   # terminal at placement time
        else:
            row["live_status"] = "Gone (cancelled/rejected)"
        rows.append(row)
    return rows


def refresh_receipt_from_ib(receipt: ExecutionReceipt, ib) -> ExecutionReceipt:
    """Update every OrderResult with live status / fills / commissions.

    Works from ANY connection (read-only included) because it rides on
    `poll_order_statuses` (account-wide reqAllOpenOrders +
    reqExecutions), unlike `enrich_receipt_with_fills` whose
    `ib.trades()` only sees orders placed by the same client session.
    Use this after a session restore, or any time the placing
    connection is gone.
    """
    rows = poll_order_statuses(receipt, ib)
    n_main = len(receipt.results)
    # poll_order_statuses emits rows positionally: results then trails.
    main_rows, trail_rows = rows[:n_main], rows[n_main:]

    def _apply(r: OrderResult, row: dict) -> OrderResult:
        return OrderResult(
            ticker=r.ticker, action=r.action, order_kind=r.order_kind,
            shares=r.shares, limit_or_trail_pct=r.limit_or_trail_pct,
            order_id=r.order_id,
            status=row["live_status"],
            message=r.message, timestamp=r.timestamp,
            fill_price=row["avg_fill_price"] or r.fill_price,
            filled_qty=(row["filled_qty"] or None) or r.filled_qty,
            commission=row["commission"] or r.commission,
            cancel_reason=r.cancel_reason,
        )

    return ExecutionReceipt(
        started_at=receipt.started_at,
        finished_at=receipt.finished_at,
        dry_run=receipt.dry_run,
        n_trades=receipt.n_trades,
        results=tuple(_apply(r, row)
                      for r, row in zip(receipt.results, main_rows)),
        trail_results=tuple(_apply(r, row)
                            for r, row in zip(receipt.trail_results, trail_rows)),
        errors=receipt.errors,
        audit_log_path=receipt.audit_log_path,
    )


# ────────────────────────────────────────────────────────────────
# Retry: resubmit cancelled orders as marketable-limit
# ────────────────────────────────────────────────────────────────

def retry_cancelled_market_orders(
    receipt: ExecutionReceipt,
    original_trades: dict[str, "Trade"],
    ib: IBExecutor,
    dry_run: bool = True,
    audit_dir: Path = DEFAULT_AUDIT_DIR,
    limit_offset_bps: float = 50.0,
    ack_wait_sec: float = _ACK_WAIT_SEC,
    include_inactive: bool = False,
) -> ExecutionReceipt:
    """Re-submit any market orders that came back Cancelled as LMTs.

    Marketable-limit style: for SELL, place a LMT at `market_price *
    (1 - offset)`; for BUY, `market_price * (1 + offset)`. Offset
    defaults to 50 bps, which sits just inside the typical spread on
    liquid ETFs and is aggressive enough to fill promptly.

    Args:
        receipt: the original execution receipt.
        original_trades: `{ticker → Trade}` from the source proposal,
            needed to look up the reference market_price for each retry.
        ib: live ib_insync IB client.
        dry_run: True (default) constructs payloads and writes audit
            but does not place.
        audit_dir: separate audit log for the retry pass.
        limit_offset_bps: how far off market to place the LMT.
        ack_wait_sec: sleep after placement to allow IB ack.

    Returns:
        A new ExecutionReceipt containing only the retry rows.
    """
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_path = audit_dir / (
        f"retry_{datetime.utcnow():%Y%m%d_%H%M%S}.jsonl"
    )
    audit_fh = audit_path.open("w", encoding="utf-8")

    started_at = _now_iso()
    results: list[OrderResult] = []

    def _is_retryable(r: OrderResult) -> bool:
        if r.order_kind != "MKT":
            return False
        s = r.status.lower()
        if s.startswith("cancel"):
            return True
        # Inactive = accepted-but-dead at IB (soft reject, restriction,
        # out-of-hours MKT). IB never reactivates these; re-placing as a
        # marketable LMT is the standard remediation. Opt-in because a
        # restricted ticker (e.g. unvested employer stock) will simply
        # fail again — visibly, with IB's reason in the result row.
        return include_inactive and s == "inactive"

    cancelled = [r for r in receipt.results if _is_retryable(r)]

    try:
        for r in cancelled:
            trade = original_trades.get(r.ticker)
            if trade is None:
                results.append(_error_result(
                    r.ticker, r.action, "LMT", r.shares,
                    "retry: no source trade found for limit-price reference",
                ))
                continue

            ref_price = trade.market_price
            if r.action == "SELL":
                limit_price = ref_price * (1 - limit_offset_bps / 10_000.0)
                ib_side = "SELL"
            else:
                limit_price = ref_price * (1 + limit_offset_bps / 10_000.0)
                ib_side = "BUY"
            limit_price = round(limit_price, 2)

            shares = r.shares
            if dry_run:
                result = OrderResult(
                    ticker=r.ticker, action=r.action, order_kind="LMT",
                    shares=shares, limit_or_trail_pct=None,
                    order_id=None, status="DRY_RUN",
                    message=(
                        f"DRY_RUN {ib_side} {shares} {r.ticker} @ LMT "
                        f"{limit_price:.2f} (retry, offset {limit_offset_bps:.0f}bps)"
                    ),
                    timestamp=_now_iso(),
                )
                results.append(result)
                _write_audit(audit_fh, result, None)
                continue

            try:
                from ib_insync import Stock, LimitOrder
            except ImportError as exc:
                results.append(_error_result(
                    r.ticker, r.action, "LMT", shares,
                    f"ib_insync not installed: {exc}",
                ))
                continue

            contract = Stock(r.ticker, "SMART", "USD")
            try:
                ib.qualifyContracts(contract)
            except Exception as exc:  # noqa: BLE001
                results.append(_error_result(
                    r.ticker, r.action, "LMT", shares,
                    f"qualifyContracts failed: {exc}",
                ))
                continue

            order = LimitOrder(ib_side, shares, limit_price)
            try:
                trade_obj = ib.placeOrder(contract, order)
                ib.sleep(ack_wait_sec)
                status = trade_obj.orderStatus.status
                order_id = getattr(trade_obj.order, "orderId", None)
                result = OrderResult(
                    ticker=r.ticker, action=r.action, order_kind="LMT",
                    shares=shares, limit_or_trail_pct=None,
                    order_id=order_id, status=status,
                    message=(
                        f"{ib_side} {shares} {r.ticker} @ LMT "
                        f"{limit_price:.2f} (retry)"
                    ),
                    timestamp=_now_iso(),
                )
                results.append(result)
                _write_audit(audit_fh, result, None)
            except Exception as exc:  # noqa: BLE001
                results.append(_error_result(
                    r.ticker, r.action, "LMT", shares,
                    f"placeOrder failed: {exc}",
                ))
    finally:
        audit_fh.close()

    return ExecutionReceipt(
        started_at=started_at,
        finished_at=_now_iso(),
        dry_run=dry_run,
        n_trades=len(cancelled),
        results=tuple(results),
        trail_results=tuple(),
        errors=tuple(),
        audit_log_path=str(audit_path),
    )
