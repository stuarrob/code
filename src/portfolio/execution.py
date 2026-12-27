"""Execute a TradeProposal against a live IB account.

**Safety-critical.** This module is the only path that places real
orders. Every code change here requires explicit unit tests
(CLAUDE.md rule).

Design:
- **Dry-run by default.** `execute_proposal(..., dry_run=True)` walks
  the proposal, constructs the exact order payloads, writes the audit
  log — but does NOT call `ib.placeOrder`. Given an IB connection (a
  read-only one is enough) a dry run also resolves every contract, so the
  preview shows the real contract ids, ticks and limit prices.
- **The proposal is re-checked against the account at send time.** The
  caller passes a snapshot taken on the sending connection; positions and
  stops must match what the proposal was built on (`verify_send_basis`),
  the account must be the one the operator reviewed, and an identical
  proposal already sent today is refused (`DuplicateSendError`).
- **Contracts by identity, never by bare symbol.** A held position trades by
  its IB contract id. A policy fund trades on the LSE (``LSEETF``) in USD,
  and IB's contract details must report the policy's ISIN and USD — an ISIN
  alone is not enough, because the sterling line of the same fund shares it
  (LSE "ACWI" and "ACWD" are both IE00B44Z5B48). Any contract that fails a
  check stops the run before the first order.
- **Limit orders.** Every order is a DAY limit priced ``LIMIT_OFFSET_BPS``
  past the reference price, rounded to the contract's tick toward the
  reference (buys down, sells up), so the worst fill is known before
  sending. The proposal budgets cash at the same limits.
- **Sells before buys.** Sells and covers go first; the walk waits for them
  to finish, then places buys only if cash plus confirmed sale proceeds
  covers every buy at its limit plus cost plus the proposal's reserve.
  Otherwise every buy is skipped and the reason recorded.
- **Audit log always.** Every attempted order (dry or live) is written
  to JSONL under `~/trade_data/ETFTrader/execution_log/`, after a header
  line carrying the proposal's fingerprint and the account.
- **Trailing stops on BUY / EXTEND only**, when the policy has a stop.
  For a BUY, TRAIL covers the full new position; for an EXTEND only the
  new shares. A stop is attached only when the buy was accepted.
- **Long-only (2026-09-15).** Sells used to leave their stops in place, so
  67 funds carried more stop shares than were held and three stops fired
  into shorts. Now: the proposal's stop plan is re-validated before any
  order; stops that would exceed post-trade holdings are cancelled FIRST,
  each confirmed, by the API client that placed them; a sell whose stop
  could not be cancelled is skipped; a sell that dies has its protection
  restored; shorts are covered with no stop attached.

Not in scope for this module:
- Sizing decisions (that's `proposal.py`).
- LLM commentary (that's `explain.py`).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol

try:
    from src.utils.logging_config import get_logger
    logger = get_logger(__name__)
except ModuleNotFoundError:
    import logging
    logger = logging.getLogger(__name__)

from src.backtesting.costs import TransactionCostModel
from src.portfolio.ib_state import (
    IBSnapshot, OpenOrder, assert_no_working_orders, assert_tradable_positions,
)
from src.portfolio.policy import SmartBetaPolicy
from src.portfolio.proposal import (
    ACTION_BUY, ACTION_COVER, ACTION_EXTEND, ACTION_SELL, LIMIT_OFFSET_BPS,
    LongOnlyViolation, Trade, TradeProposal, validate_long_only,
)
from src.portfolio.strategy import strategy_snapshot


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
# After the sells are placed, poll their status this many times, this many
# seconds apart (3 minutes in all), before deciding whether buys can go.
_FILL_POLLS = 90
_FILL_POLL_SEC = 2.0

# Where the policy's UCITS funds trade, and in which currency (CLAUDE.md
# safety rule 6: identified by ISIN, LSE USD lines).
POLICY_FUND_EXCHANGE = "LSEETF"
POLICY_FUND_CURRENCY = "USD"
# Routing for positions outside the policy (the US ETFs being sold): by
# contract id, through IB's smart router.
HELD_ROUTE_EXCHANGE = "SMART"
# Tick used to price a dry-run preview made without an IB connection, where
# the contract's real tick is unknown. Never used for a live order.
_OFFLINE_TICK = 0.01

# Sells raise cash, covers close shorts, then buys redeploy.
_ACTION_ORDER = {ACTION_SELL: 0, ACTION_COVER: 1, ACTION_EXTEND: 2, ACTION_BUY: 3}
# Statuses meaning the order will never execute (any further).
_DEAD_STATUSES = frozenset({"ERROR", "Inactive", "Cancelled", "ApiCancelled"})
# Statuses after which an order's fill quantity will not change.
_TERMINAL_STATUSES = _DEAD_STATUSES | {"Filled"}
# Statuses confirming a stop cancel (DRY_RUN stands in for a confirmed cancel).
_CANCEL_OK = frozenset({"Cancelled", "ApiCancelled", "DRY_RUN"})
_ORDER_OK = frozenset({"Filled", "Submitted", "PreSubmitted", "DRY_RUN"})


# ────────────────────────────────────────────────────────────────
# Errors — each raised before any order is cancelled or placed
# ────────────────────────────────────────────────────────────────

class StaleProposalError(RuntimeError):
    """The account no longer matches the state the proposal was built on."""


class AccountMismatchError(RuntimeError):
    """The sending connection is on a different account from the one reviewed."""


class DuplicateSendError(RuntimeError):
    """An identical proposal was already sent live today."""


class ContractResolutionError(RuntimeError):
    """A traded ticker could not be pinned to exactly one verified IB contract."""


# ────────────────────────────────────────────────────────────────
# Data classes
# ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class OrderResult:
    """The outcome of one order, cancel or skip.

    For dry-run mode, `status = "DRY_RUN"` and `order_id` is None.
    For a real order, `status` mirrors IB's orderStatus.status.

    ``filled_qty`` is None until a fill quantity has been observed from IB
    (after the sell wait, or by `refresh_receipt_from_ib`); 0 then means "IB
    reports no fills". A retry refuses a row whose fill is unknown.
    ``conid`` / ``exchange`` / ``min_tick`` / ``account`` record the contract
    and account the order went to, so a retry re-uses them exactly.
    """
    ticker: str
    action: str          # BUY / SELL / EXTEND / COVER / TRAIL / CANCEL
    order_kind: str      # LMT / TRAIL / CANCEL
    shares: int
    limit_or_trail_pct: Optional[float]  # decimal trail for TRAIL, else None
    order_id: Optional[int]
    status: str
    message: str
    timestamp: str
    fill_price: Optional[float] = None
    filled_qty: Optional[int] = None
    commission: Optional[float] = None
    cancel_reason: Optional[str] = None
    limit_price: Optional[float] = None
    conid: Optional[int] = None
    exchange: Optional[str] = None
    min_tick: Optional[float] = None
    account: Optional[str] = None


@dataclass(frozen=True)
class ExecutionReceipt:
    """Full record of an execution attempt.

    Attributes:
        started_at: ISO timestamp (UTC) when execute_proposal began.
        finished_at: ISO timestamp when the last order returned.
        dry_run: True if no orders actually went to IB.
        n_trades: number of Trade rows in the input proposal.
        results: per-trade result rows (main orders).
        trail_results: per-BUY/EXTEND trailing-stop results.
        errors: strings for any failure recorded during the walk.
        audit_log_path: where the JSONL log was written.
        cancel_results: stop cancellations, in order.
        fingerprint: `proposal_fingerprint` of the proposal executed.
        cash_reserve: the proposal's reserve (USD), which a retry's buys keep.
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
    fingerprint: str = ""
    cash_reserve: float = 0.0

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


@dataclass(frozen=True)
class ResolvedContract:
    """One ticker pinned to a verified IB contract.

    Attributes:
        ticker: the IB symbol used in the proposal.
        conid: IB contract id (0 only in an offline dry run of a fund not held).
        exchange: where the order is routed (``LSEETF`` or ``SMART``).
        min_tick: price increment for limit prices (USD).
        verified: True when IB's contract details were checked; False for an
            offline dry run, which must never feed a live order.
        description: one line saying how the contract was identified.
    """
    ticker: str
    conid: int
    exchange: str
    min_tick: float
    verified: bool
    description: str


# ────────────────────────────────────────────────────────────────
# IB client interface (dependency injection point for testing)
# ────────────────────────────────────────────────────────────────

class IBExecutor(Protocol):
    """Minimal surface for placing orders. `ib_insync.IB` satisfies this.

    Kept as a Protocol so tests can pass a mock/stub without depending
    on the real IB Gateway being up.
    """
    def reqContractDetails(self, contract) -> list: ...
    def placeOrder(self, contract, order): ...
    def sleep(self, seconds: float) -> None: ...


# ────────────────────────────────────────────────────────────────
# Pre-send checks
# ────────────────────────────────────────────────────────────────

def proposal_fingerprint(proposal: TradeProposal) -> str:
    """A stable hash of what a proposal would do: trades and stop cancels.

    Two proposals with the same fingerprint send the same orders, so a second
    live send of one fingerprint on the same day is refused.
    """
    payload = {
        "trades": sorted((t.ticker, t.action, int(t.delta_shares)) for t in proposal.trades),
        "cancels": sorted(
            (s.ticker, o.perm_id, o.open_qty)
            for s in proposal.stop_plan for o in s.cancel_orders
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def already_sent_today(fingerprint: str, audit_dir: Path, today: str) -> Optional[Path]:
    """The audit file of a live send of ``fingerprint`` on ``today``, if any.

    Args:
        fingerprint: from :func:`proposal_fingerprint`.
        audit_dir: the execution audit directory.
        today: UTC date as ``YYYYMMDD`` (audit files are named by UTC time).

    Returns:
        The first matching audit file, or None.
    """
    for path in sorted(Path(audit_dir).glob(f"execution_{today}_*.jsonl")):
        try:
            with path.open(encoding="utf-8") as fh:
                header = json.loads(fh.readline() or "{}")
        except (OSError, json.JSONDecodeError) as exc:
            # An unreadable audit file cannot prove the send did not happen.
            raise DuplicateSendError(
                f"cannot read audit file {path} to rule out a duplicate send: {exc}"
            ) from exc
        if (header.get("record") == "header" and header.get("fingerprint") == fingerprint
                and header.get("dry_run") is False):
            return path
    return None


def verify_send_basis(proposal: TradeProposal, basis: IBSnapshot) -> None:
    """Raise if the account differs from the state the proposal was built on.

    ``basis`` is the send-time snapshot after `strategy_snapshot` (cash sleeve
    removed), the same view `propose_trades` saw. Checked: long shares per
    ticker against the stop plan (which lists every ticker held, stopped or
    traded), shorts against the covers, and the open trailing stops per
    ticker against the plan's, by permanent id.

    Raises:
        StaleProposalError: listing every difference.
    """
    problems: list[str] = []
    plans = {s.ticker: s for s in proposal.stop_plan}
    held = {p.ticker: int(p.shares) for p in basis.long_positions}
    for ticker in sorted(set(held) | {t for t, s in plans.items() if s.current_shares > 0}):
        planned = plans[ticker].current_shares if ticker in plans else 0
        if held.get(ticker, 0) != planned:
            problems.append(f"{ticker}: holds {held.get(ticker, 0)}, proposal assumed {planned}")

    shorts = {p.ticker: int(round(-float(p.shares))) for p in basis.short_positions}
    covers = {t.ticker: -t.current_shares for t in proposal.trades if t.action == ACTION_COVER}
    for ticker in sorted(set(shorts) | set(covers)):
        if shorts.get(ticker, 0) != covers.get(ticker, 0):
            problems.append(
                f"{ticker}: short {shorts.get(ticker, 0)}, proposal covers {covers.get(ticker, 0)}"
            )

    live_stops: dict[str, set[int]] = {}
    for o in basis.open_trails:
        live_stops.setdefault(o.ticker, set()).add(o.perm_id)
    planned_stops = {t: {o.perm_id for o in s.existing_stops} for t, s in plans.items()}
    for ticker in sorted(set(live_stops) | set(planned_stops)):
        if live_stops.get(ticker, set()) != planned_stops.get(ticker, set()):
            problems.append(
                f"{ticker}: open stops {sorted(live_stops.get(ticker, set()))}, proposal "
                f"assumed {sorted(planned_stops.get(ticker, set()))}"
            )
    if problems:
        raise StaleProposalError(
            "the account changed since the proposal was built — rebuild it: "
            + "; ".join(problems)
        )


def resolve_contracts(
    tickers: Iterable[str],
    policy: SmartBetaPolicy,
    snapshot: IBSnapshot,
    ib: Optional[IBExecutor],
) -> dict[str, ResolvedContract]:
    """Pin every ticker to one IB contract, verified against IB if connected.

    Policy funds (holdings, benchmark, sleeve) are looked up as
    ``Stock(ticker, LSEETF, USD)``; IB must return exactly one contract, a
    stock, in USD, whose ISIN matches the policy and — if the fund is held —
    whose contract id matches the position. Any other ticker must be a held
    position and is looked up by its contract id. With ``ib=None`` (offline
    dry run) nothing is verified and the result is marked unverified.

    Args:
        tickers: the tickers to resolve.
        policy: names the policy funds and their ISINs.
        snapshot: the send-time account snapshot (for held contract ids).
        ib: a connected IB client (read-only suffices), or None.

    Returns:
        ``{ticker: ResolvedContract}``.

    Raises:
        ContractResolutionError: for the first ticker that fails a check.
    """
    funds = {f.ticker: f for f in policy.funds}
    held = {p.ticker: p for p in snapshot.positions}
    out: dict[str, ResolvedContract] = {}
    for ticker in sorted(set(tickers)):
        fund, pos = funds.get(ticker), held.get(ticker)
        if fund is None and (pos is None or not pos.conid):
            raise ContractResolutionError(
                f"{ticker}: not a policy fund and not a held position with a contract id"
            )
        exchange = POLICY_FUND_EXCHANGE if fund is not None else HELD_ROUTE_EXCHANGE
        if ib is None:
            out[ticker] = ResolvedContract(
                ticker=ticker, conid=int(pos.conid) if pos is not None else 0,
                exchange=exchange, min_tick=_OFFLINE_TICK, verified=False,
                description=(f"{ticker} {POLICY_FUND_EXCHANGE} {POLICY_FUND_CURRENCY} "
                             f"ISIN {fund.isin} (not checked: no IB connection)"
                             if fund is not None else
                             f"conid {pos.conid} via {HELD_ROUTE_EXCHANGE} "
                             f"(not checked: no IB connection)"),
            )
            continue

        from ib_insync import Contract, Stock
        spec = (Stock(ticker, POLICY_FUND_EXCHANGE, POLICY_FUND_CURRENCY) if fund is not None
                else Contract(conId=int(pos.conid), exchange=HELD_ROUTE_EXCHANGE))
        try:
            details = list(ib.reqContractDetails(spec))
        except Exception as exc:  # noqa: BLE001 — surfaced as a resolution failure
            raise ContractResolutionError(f"{ticker}: reqContractDetails failed: {exc}") from exc
        if len(details) != 1:
            raise ContractResolutionError(
                f"{ticker}: IB returned {len(details)} contracts for {spec}; need exactly one"
            )
        d = details[0]
        c = d.contract
        if c.secType != "STK":
            raise ContractResolutionError(f"{ticker}: IB contract is {c.secType}, not STK")
        if fund is not None:
            isins = [tv.value for tv in (d.secIdList or []) if tv.tag == "ISIN"]
            if isins != [fund.isin]:
                raise ContractResolutionError(
                    f"{ticker}: IB reports ISIN {isins or 'none'}, policy says {fund.isin}"
                )
            if c.currency != POLICY_FUND_CURRENCY:
                raise ContractResolutionError(
                    f"{ticker}: IB contract trades in {c.currency}, policy fund line is "
                    f"{POLICY_FUND_CURRENCY}"
                )
        if pos is not None and pos.conid and int(c.conId) != int(pos.conid):
            raise ContractResolutionError(
                f"{ticker}: IB contract id {c.conId} is not the held position's {pos.conid}"
            )
        min_tick = float(d.minTick or 0.0)
        if min_tick <= 0:
            raise ContractResolutionError(f"{ticker}: IB reports no price tick")
        out[ticker] = ResolvedContract(
            ticker=ticker, conid=int(c.conId), exchange=exchange, min_tick=min_tick,
            verified=True,
            description=(f"conid {c.conId} {c.symbol} {c.currency} via {exchange}"
                         + (f", ISIN {fund.isin}" if fund is not None else "")),
        )
    return out


def limit_price(reference: float, side: str, offset_bps: float, min_tick: float) -> float:
    """The limit price for an order: ``offset_bps`` past ``reference``.

    Rounded to ``min_tick`` toward the reference — buys down, sells up — so the
    limit never sits further than ``offset_bps`` from the reference, which is
    what the proposal's cash cap assumes.

    Args:
        reference: reference price (USD/share), > 0.
        side: ``"BUY"`` or ``"SELL"``.
        offset_bps: basis points past the reference.
        min_tick: price increment, > 0.

    Raises:
        ValueError: non-positive reference or tick, or an unknown side.
    """
    if reference <= 0 or min_tick <= 0:
        raise ValueError(f"reference {reference} and tick {min_tick} must be positive")
    offset = offset_bps / 10_000.0
    if side == "BUY":
        ticks = math.floor(reference * (1.0 + offset) / min_tick + 1e-9)
    elif side == "SELL":
        ticks = math.ceil(reference * (1.0 - offset) / min_tick - 1e-9)
    else:
        raise ValueError(f"unknown side {side!r}")
    return round(ticks * min_tick, 8)


def _order_contract(rc: ResolvedContract):
    """The ib_insync contract an order is sent to: contract id plus route."""
    from ib_insync import Contract
    return Contract(conId=rc.conid, exchange=rc.exchange)


# ────────────────────────────────────────────────────────────────
# Main entry point
# ────────────────────────────────────────────────────────────────

def execute_proposal(
    proposal: TradeProposal,
    policy: SmartBetaPolicy,
    snapshot: IBSnapshot,
    ib: Optional[IBExecutor] = None,
    dry_run: bool = True,
    audit_dir: Path = DEFAULT_AUDIT_DIR,
    attach_trailing_stops: Optional[bool] = None,
    ack_wait_sec: float = _ACK_WAIT_SEC,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    client_connector: Optional[Callable[[int], IBExecutor]] = None,
    expected_account: Optional[str] = None,
    limit_offset_bps: float = LIMIT_OFFSET_BPS,
    fill_polls: int = _FILL_POLLS,
    fill_poll_sec: float = _FILL_POLL_SEC,
) -> ExecutionReceipt:
    """Check the proposal against the account, then cancel, sell, and buy.

    Before any order: the account must be ``expected_account`` (live), the
    proposal must be long-only and match ``snapshot`` (`verify_send_basis`),
    the same proposal must not have been sent live today, and every traded
    ticker must resolve to a verified contract. Any failure raises and
    nothing is sent.

    Then: (1) cancel the stops the stop plan marks, each confirmed; (2) sells
    and covers as limit orders, then wait for them to finish; (3) buys and
    extends as limit orders, only if cash plus confirmed sale proceeds covers
    them at their limits plus cost plus ``proposal.cash_reserve``; a stop
    after each accepted buy when the policy has one; (4) restore protection
    where a sell died or a cancel only partly succeeded; (5) re-cover shares
    whose stop was cancelled.

    Args:
        proposal: the ground-truth trade blotter from `propose_trades`.
        policy: the policy (funds, ISINs, ``trailing_stop_pct``).
        snapshot: the account now — for a live send, taken on the sending
            connection immediately before this call. Supplies held contract
            ids, cash and the account id.
        ib: an ib_insync `IB` client (or test stub). Required live; in a dry
            run it is optional and only used to resolve contracts.
        dry_run: if True, construct payloads and log them but do NOT
            call `ib.placeOrder`. Default True for safety.
        audit_dir: where to write the JSONL log.
        attach_trailing_stops: defaults to ``policy.trailing_stop_pct > 0``.
        ack_wait_sec: seconds to sleep after each order for IB's ack.
        progress_callback: ``(step, total, message)`` for the UI.
        client_connector: returns a write connection for an API client id.
            Needed to cancel stops placed by other client ids; defaults to
            ``ib`` for every id, which can cancel only ``ib``'s own orders.
        expected_account: the account the operator reviewed. Required live.
        limit_offset_bps: limit distance from the reference price.
        fill_polls, fill_poll_sec: how long to wait for sells to finish.

    Returns:
        ExecutionReceipt with per-order results.

    Raises:
        ValueError: live mode without an IB client or expected account.
        AccountMismatchError, LongOnlyViolation, StaleProposalError,
        UnsupportedPositionError, DuplicateSendError,
        ContractResolutionError: all before any order is cancelled or placed.

    Once orders start, an individual failure is recorded in the receipt and
    the walk continues; it never raises.
    """
    if not dry_run and ib is None:
        raise ValueError("ib client is required when dry_run=False")
    if not dry_run and not expected_account:
        raise ValueError("expected_account is required when dry_run=False")
    if expected_account and snapshot.account != expected_account:
        raise AccountMismatchError(
            f"sending connection is on account {snapshot.account}, the proposal was "
            f"reviewed on {expected_account} — nothing sent"
        )
    violations = validate_long_only(proposal)
    if violations:
        raise LongOnlyViolation(
            "refusing to execute — the proposal could leave the account short: "
            + "; ".join(violations)
        )
    verify_send_basis(proposal, strategy_snapshot(snapshot, policy))

    started = datetime.utcnow()
    fingerprint = proposal_fingerprint(proposal)
    if not dry_run:
        previous = already_sent_today(fingerprint, audit_dir, f"{started:%Y%m%d}")
        if previous is not None:
            raise DuplicateSendError(
                f"this exact proposal was already sent today (audit {previous.name}); "
                f"check the order monitor, and rebuild the proposal from a fresh snapshot"
            )

    connector = client_connector or (lambda _client_id: ib)
    if attach_trailing_stops is None:
        attach_trailing_stops = policy.trailing_stop_pct > 0
    to_resolve = {t.ticker for t in proposal.trades}
    if attach_trailing_stops:
        to_resolve |= {s.ticker for s in proposal.stop_plan if s.recover_stop_shares > 0}
    contracts = resolve_contracts(to_resolve, policy, snapshot, ib)
    if not dry_run:
        unverified = sorted(t for t, rc in contracts.items() if not rc.verified)
        if unverified:
            raise ContractResolutionError(f"unverified contracts in a live send: {unverified}")

    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_path = audit_dir / f"execution_{started:%Y%m%d_%H%M%S}.jsonl"
    audit_log_fh = audit_path.open("w", encoding="utf-8")
    audit_log_fh.write(json.dumps({
        "record": "header", "fingerprint": fingerprint, "account": snapshot.account,
        "dry_run": dry_run, "started_at": started.isoformat(timespec="seconds"),
        "cash_reserve": proposal.cash_reserve,
        "contracts": {t: rc.description for t, rc in sorted(contracts.items())},
    }) + "\n")
    audit_log_fh.flush()

    started_at = started.isoformat(timespec="seconds")
    results: list[OrderResult] = []
    trail_results: list[OrderResult] = []
    cancel_results: list[OrderResult] = []
    errors: list[str] = []

    actioned = sorted(proposal.trades, key=lambda t: _ACTION_ORDER[t.action])
    reducing = [t for t in actioned if t.action in (ACTION_SELL, ACTION_COVER)]
    adding = [t for t in actioned if t.action in (ACTION_BUY, ACTION_EXTEND)]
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
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:  # noqa: BLE001 — see below
                # A UI callback must never stop a send half-way. Streamlit
                # signals a rerun (a click during the send) by raising a
                # BaseException from its widget calls; letting it through
                # would leave sales out and buys or stop restores unsent.
                logger.warning(f"progress callback raised {type(exc).__name__}: {exc}")

    def _trail(ticker: str, shares: int, why: str) -> None:
        _progress(f"TRAIL {shares} {ticker} @ {policy.trailing_stop_pct:.0%}{why}")
        trail = _place_trailing_stop(
            contracts[ticker], shares=shares, trail_pct=policy.trailing_stop_pct,
            ib=ib, dry_run=dry_run, ack_wait_sec=ack_wait_sec, account=snapshot.account,
        )
        trail_results.append(trail)
        _write_audit(audit_log_fh, trail, None)

    def _place(trade: Trade):
        return _place_limit_trade(trade, contracts[trade.ticker], ib, dry_run, ack_wait_sec,
                                  limit_offset_bps, snapshot.account)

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

        # 2. Sells and covers, then wait for them to finish.
        placed: list[tuple[Trade, OrderResult, object]] = []
        for trade in reducing:
            _progress(f"{trade.action} {abs(trade.delta_shares)} {trade.ticker}")
            if trade.ticker in blocked and trade.delta_shares < 0:
                result = _error_result(
                    trade.ticker, trade.action, "LMT", abs(trade.delta_shares),
                    "skipped: an existing stop could not be cancelled, so selling "
                    "could leave stops larger than the shares held",
                )
                results.append(result)
                _write_audit(audit_log_fh, result, trade)
                continue
            result, trade_obj = _place(trade)
            _write_audit(audit_log_fh, result, trade)
            placed.append((trade, result, trade_obj))

        if not dry_run:
            _wait_until_finished([obj for _, _, obj in placed if obj is not None],
                                 ib, fill_polls, fill_poll_sec)
        restored: set[str] = set()
        net_proceeds = 0.0
        for trade, result, trade_obj in placed:
            result = _final_state(result, trade_obj, dry_run)
            results.append(result)
            filled = result.filled_qty or 0
            price = result.fill_price if result.fill_price else trade.market_price
            cost = trade.est_cost * filled / max(abs(trade.delta_shares), 1)
            sign = 1.0 if trade.delta_shares < 0 else -1.0  # sells raise, covers spend
            net_proceeds += sign * filled * price - cost
            if (trade.action == ACTION_SELL and result.status in _DEAD_STATUSES
                    and cancelled_qty.get(trade.ticker)):
                # The sale did not happen but its stops were cancelled:
                # put the shares still held back under a stop.
                plan = plans[trade.ticker]
                restore = plan.current_shares - (
                    plan.existing_stop_shares - cancelled_qty[trade.ticker]
                )
                if attach_trailing_stops and restore > 0:
                    _trail(trade.ticker, restore, " (sell failed — restoring protection)")
                restored.add(trade.ticker)

        # 3. Buys, only if confirmed cash covers them at their limits.
        buy_limits = {
            t.ticker: limit_price(t.market_price, "BUY", limit_offset_bps,
                                  contracts[t.ticker].min_tick)
            for t in adding
        }
        required = proposal.cash_reserve + sum(
            t.delta_shares * buy_limits[t.ticker] + t.est_cost for t in adding
        )
        available = float(snapshot.cash) + net_proceeds
        buys_allowed = available + 1e-6 >= required
        if adding and not buys_allowed:
            errors.append(
                f"buys skipped: cash after confirmed sales ${available:,.2f} is below the "
                f"${required:,.2f} the buys need at their limits plus cost plus the "
                f"${proposal.cash_reserve:,.2f} reserve; re-run once the sales have filled"
            )
        for trade in adding:
            _progress(f"{trade.action} {trade.delta_shares} {trade.ticker}")
            if not buys_allowed:
                result = _error_result(
                    trade.ticker, trade.action, "LMT", trade.delta_shares,
                    f"skipped: confirmed cash ${available:,.2f} < ${required:,.2f} needed",
                )
                results.append(result)
                _write_audit(audit_log_fh, result, trade)
                continue
            result, _ = _place(trade)
            results.append(result)
            _write_audit(audit_log_fh, result, trade)
            if (attach_trailing_stops and result.status not in _DEAD_STATUSES
                    and _compute_trail_qty(trade) > 0):
                _trail(trade.ticker, _compute_trail_qty(trade), "")

        # 4. Blocked tickers: restore shares a partial cancel left without a stop.
        for ticker in sorted(blocked):
            plan = plans[ticker]
            restore = plan.current_shares - (
                plan.existing_stop_shares - cancelled_qty.get(ticker, 0)
            )
            if attach_trailing_stops and cancelled_qty.get(ticker) and restore > 0:
                _trail(ticker, restore, " (cancel incomplete — restoring protection)")
            restored.add(ticker)

        # 5. Re-cover shares whose stop was cancelled to fit the new holding.
        for plan in proposal.stop_plan:
            if (attach_trailing_stops and plan.recover_stop_shares > 0
                    and plan.ticker not in restored):
                _trail(plan.ticker, plan.recover_stop_shares, " (re-cover after resize)")

    except Exception as exc:  # noqa: BLE001 — recorded loudly in the receipt and the log
        errors.append(f"execute_proposal: unexpected error: {exc}")
        logger.exception("execute_proposal caught unexpected exception")
    finally:
        audit_log_fh.close()

    return ExecutionReceipt(
        started_at=started_at,
        finished_at=_now_iso(),
        dry_run=dry_run,
        n_trades=len(proposal.trades),
        results=tuple(results),
        trail_results=tuple(trail_results),
        errors=tuple(errors),
        audit_log_path=str(audit_path),
        cancel_results=tuple(cancel_results),
        fingerprint=fingerprint,
        cash_reserve=float(proposal.cash_reserve),
    )


# ────────────────────────────────────────────────────────────────
# Order placement helpers
# ────────────────────────────────────────────────────────────────

def _place_limit_trade(
    trade: Trade, rc: ResolvedContract, ib: Optional[IBExecutor], dry_run: bool,
    ack_wait_sec: float, offset_bps: float, account: str,
) -> tuple[OrderResult, object]:
    """Place one DAY limit order for ``trade``. Returns (result, IB trade or None)."""
    ib_side = "BUY" if trade.delta_shares > 0 else "SELL"
    shares = abs(int(trade.delta_shares))
    price = limit_price(trade.market_price, ib_side, offset_bps, rc.min_tick)
    label = f"{ib_side} {shares} {trade.ticker} @ LMT {price:.4f} DAY ({rc.description})"

    def _result(status: str, message: str, order_id: Optional[int] = None) -> OrderResult:
        return OrderResult(
            ticker=trade.ticker, action=trade.action, order_kind="LMT", shares=shares,
            limit_or_trail_pct=None, order_id=order_id, status=status, message=message,
            timestamp=_now_iso(), limit_price=price, conid=rc.conid,
            exchange=rc.exchange, min_tick=rc.min_tick, account=account,
        )

    if dry_run:
        return _result("DRY_RUN", f"DRY_RUN {label}"), None

    from ib_insync import LimitOrder
    order = LimitOrder(ib_side, shares, price, tif="DAY", account=account)
    try:
        trade_obj = ib.placeOrder(_order_contract(rc), order)
        ib.sleep(ack_wait_sec)
    except Exception as exc:  # noqa: BLE001 — recorded as an ERROR row
        return _result("ERROR", f"{label}: placeOrder failed: {exc}"), None
    return _result(trade_obj.orderStatus.status, label,
                   getattr(trade_obj.order, "orderId", None)), trade_obj


def _wait_until_finished(trade_objs: list, ib: IBExecutor, polls: int, poll_sec: float) -> None:
    """Sleep until every order is terminal (filled or dead), at most ``polls`` times."""
    for _ in range(polls):
        if all(t.orderStatus.status in _TERMINAL_STATUSES for t in trade_objs):
            return
        ib.sleep(poll_sec)


def _final_state(result: OrderResult, trade_obj, dry_run: bool) -> OrderResult:
    """The placement result updated with IB's status and fills after the wait.

    In a dry run the order is assumed filled in full at the reference price,
    so the preview shows the buys the real run would place if the sales fill.
    """
    if dry_run:
        return replace(result, filled_qty=result.shares)
    if trade_obj is None:
        return replace(result, filled_qty=0)
    status = trade_obj.orderStatus
    filled = int(status.filled or 0)
    return replace(
        result, status=status.status, filled_qty=filled,
        fill_price=float(status.avgFillPrice) if filled else None,
    )


def _place_trailing_stop(rc: ResolvedContract, shares: int, trail_pct: float,
                         ib: Optional[IBExecutor], dry_run: bool,
                         ack_wait_sec: float, account: str) -> OrderResult:
    """Attach a GTC TRAIL SELL covering `shares` at `trail_pct` (decimal, e.g. 0.10)."""
    label = f"TRAIL SELL {shares} {rc.ticker} @ {trail_pct:.1%} GTC ({rc.description})"

    def _result(status: str, message: str, order_id: Optional[int] = None) -> OrderResult:
        return OrderResult(
            ticker=rc.ticker, action="TRAIL", order_kind="TRAIL", shares=shares,
            limit_or_trail_pct=trail_pct, order_id=order_id, status=status,
            message=message, timestamp=_now_iso(), conid=rc.conid,
            exchange=rc.exchange, min_tick=rc.min_tick, account=account,
        )

    if dry_run:
        return _result("DRY_RUN", f"DRY_RUN {label}")

    from ib_insync import Order
    order = Order()
    order.action = "SELL"
    order.totalQuantity = shares
    order.orderType = "TRAIL"
    # IB expects trailing_percent as a whole percent (10 not 0.10).
    order.trailingPercent = float(trail_pct * 100)
    order.tif = "GTC"
    order.account = account
    try:
        trade_obj = ib.placeOrder(_order_contract(rc), order)
        ib.sleep(ack_wait_sec)
    except Exception as exc:  # noqa: BLE001 — recorded as an ERROR row
        return _result("ERROR", f"{label}: placeOrder failed: {exc}")
    return _result(trade_obj.orderStatus.status, label, getattr(trade_obj.order, "orderId", None))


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


def _read_audit(path: Path) -> tuple[dict, list[dict]]:
    """(header, rows) of an audit JSONL file; header is {} if absent."""
    header: dict = {}
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("record") == "header":
                header = d
            else:
                rows.append(d)
    return header, rows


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
        path: an `execution_*.jsonl` file under the audit dir. The first line
            is a header (fingerprint, account, dry_run); each later line is
            `asdict(OrderResult)` plus an optional `source_trade` dict.

    Returns:
        ExecutionReceipt with results / trail_results / cancel_results split
        on order_kind. `dry_run` comes from the header.
    """
    path = Path(path)
    known = {f.name for f in fields(OrderResult)}
    header: dict = {}
    results: list[OrderResult] = []
    trails: list[OrderResult] = []
    cancels: list[OrderResult] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("record") == "header":
                header = d
                continue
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
        started_at=header.get("started_at") or (timestamps[0] if timestamps else ""),
        finished_at=timestamps[-1] if timestamps else "",
        dry_run=bool(header.get("dry_run", True)),
        n_trades=len(results),
        results=tuple(results),
        trail_results=tuple(trails),
        audit_log_path=str(path),
        cancel_results=tuple(cancels),
        fingerprint=header.get("fingerprint", ""),
        cash_reserve=float(header.get("cash_reserve", 0.0)),
    )


def load_reference_prices_from_audit(path: Path) -> dict[str, object]:
    """Rebuild the `{ticker → trade-like}` map the retry pass needs.

    `retry_unfilled_orders` only reads `.market_price` off each original
    Trade (as the limit reference). The audit JSONL stores that price per
    order in `source_trade.market_price`, so after a session wipe we can
    reconstruct a duck-typed stand-in without the original proposal. The
    reference is the price AT SEND TIME; a stale-priced limit either fills
    at market or rests unfilled, it cannot fill worse than its limit.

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

    Unlike `ib.trades()`, which only sees orders placed by the same
    connection, this uses account-wide requests so the applet's monitor panel can
    poll from a fresh read-only connection long after the placing
    session disconnected:

      - `ib.reqAllOpenOrders()`  — working orders across all client IDs
      - `ib.reqExecutions()`     — today's executions account-wide

    Raises whatever IB raises if either request fails.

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

    # A failed request raises: a row reading "0 filled" because IB was not
    # reachable would let a retry resend shares that had already traded.
    open_by_key: dict[tuple, object] = {}
    for tr in ib.reqAllOpenOrders():
        open_by_key[(tr.order.orderId, tr.contract.symbol)] = tr

    fills_qty: dict[tuple, float] = {}
    fills_notional: dict[tuple, float] = {}
    fills_commission: dict[tuple, float] = {}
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
    `poll_order_statuses` (account-wide reqAllOpenOrders + reqExecutions).
    Use this after a session restore, or any time the placing connection
    is gone.

    A row IB was polled for gets ``filled_qty`` set to what IB reports,
    including 0 — 0 then means "no fills today", which a retry relies on.
    Rows with no order id (errors, dry runs) keep their values.
    """
    rows = poll_order_statuses(receipt, ib)
    n_main = len(receipt.results)
    # poll_order_statuses emits rows positionally: results then trails.
    main_rows, trail_rows = rows[:n_main], rows[n_main:]

    def _apply(r: OrderResult, row: dict) -> OrderResult:
        if r.order_id is None:
            return r
        return replace(
            r, status=row["live_status"],
            fill_price=row["avg_fill_price"] or r.fill_price,
            filled_qty=int(row["filled_qty"]),
            commission=row["commission"] or r.commission,
        )

    return replace(
        receipt,
        results=tuple(_apply(r, row) for r, row in zip(receipt.results, main_rows)),
        trail_results=tuple(_apply(r, row) for r, row in zip(receipt.trail_results, trail_rows)),
    )


# ────────────────────────────────────────────────────────────────
# Retry: resubmit the unfilled remainder of dead orders
# ────────────────────────────────────────────────────────────────

# Statuses of an order that will never fill further, so its unfilled
# remainder may be resubmitted. "Filled (partial)" and "Gone (...)" are the
# monitor's labels for an order no longer working (see poll_order_statuses).
_RETRYABLE = frozenset({"cancelled", "apicancelled", "filled (partial)",
                        "gone (cancelled/rejected)"})


def retry_unfilled_orders(
    receipt: ExecutionReceipt,
    original_trades: dict[str, "Trade"],
    ib: Optional[IBExecutor],
    snapshot: IBSnapshot,
    dry_run: bool = True,
    audit_dir: Path = DEFAULT_AUDIT_DIR,
    limit_offset_bps: float = LIMIT_OFFSET_BPS,
    ack_wait_sec: float = _ACK_WAIT_SEC,
    include_inactive: bool = False,
    expected_account: Optional[str] = None,
    today: Optional[str] = None,
    cost_model: Optional[TransactionCostModel] = None,
) -> ExecutionReceipt:
    """Resubmit the UNFILLED remainder of dead limit orders, once per send.

    For each main order that will never fill further, the new order is for
    ``shares - filled_qty`` — never the original quantity, which after a
    partial fill would buy or sell twice. Checked before any order:

      - the receipt is from today (UTC): IB reports only today's fills, so an
        older partial fill would read as 0;
      - live: the send's account is ``expected_account`` and the snapshot's;
      - the account (``snapshot``, taken now on the sending connection) holds
        only USD stocks and has no working order other than trailing stops —
        so the originals are dead and nothing else is in flight;
      - no live retry of this send has placed an order before (one retry per
        send), and no live send has gone after this one.

    Then per row: a fill that is unknown (``filled_qty`` None: the receipt was
    not refreshed from IB) is refused; a sale larger than the shares held now
    less their open stops is refused (long-only); buys go only if cash now
    covers all of them at their limits plus cost plus the receipt's reserve.
    Each order goes to the contract and account the original went to.

    Args:
        receipt: the execution receipt, refreshed by `refresh_receipt_from_ib`.
        original_trades: `{ticker → Trade}` (or stand-ins with
            `.market_price`) — the limit reference.
        ib: live ib_insync IB client; may be None in a dry run.
        snapshot: the account now (for a live retry, on the sending connection).
        dry_run: True (default) constructs payloads and writes audit
            but does not place.
        audit_dir: where execution and retry audit files live.
        limit_offset_bps: how far past the reference to place the limit.
        ack_wait_sec: sleep after placement to allow IB ack.
        include_inactive: also retry Inactive orders (IB soft rejects).
        expected_account: the account the operator reviewed. Required live.
        today: UTC date ``YYYY-MM-DD``; defaults to now. For tests.
        cost_model: estimates buy costs for the cash check.

    Returns:
        A new ExecutionReceipt containing only the retry rows.

    Raises:
        ValueError: live mode without an IB client or expected account.
        StaleProposalError, AccountMismatchError, DuplicateSendError,
        UnsupportedPositionError, WorkingOrderError: before any order.
    """
    if not dry_run and ib is None:
        raise ValueError("ib client is required when dry_run=False")
    if not dry_run and not expected_account:
        raise ValueError("expected_account is required when dry_run=False")
    now = datetime.utcnow()
    today = today or f"{now:%Y-%m-%d}"
    if receipt.started_at[:10] != today:
        raise StaleProposalError(
            f"receipt is from {receipt.started_at[:10] or 'an unknown date'}, not today "
            f"({today}); IB reports only today's fills, so a retry could double a "
            f"partial fill — rebuild the proposal from a fresh snapshot instead"
        )
    accounts = {r.account for r in receipt.results if r.account}
    if expected_account and (snapshot.account != expected_account
                             or accounts - {expected_account}):
        raise AccountMismatchError(
            f"retry on account {snapshot.account}, receipt orders on {sorted(accounts)}, "
            f"reviewed account {expected_account} — nothing sent"
        )
    assert_tradable_positions(snapshot)
    assert_no_working_orders(snapshot)
    if not dry_run:
        if not receipt.fingerprint:
            raise DuplicateSendError("receipt has no fingerprint, so a repeat retry "
                                     "cannot be ruled out — nothing sent")
        for path in sorted(Path(audit_dir).glob("retry_*.jsonl")):
            header, rows = _read_audit(path)
            # Only a retry that placed an order counts: one refused row by row
            # sent nothing and must not strand the remainder.
            if (header.get("record") == "header" and header.get("dry_run") is False
                    and header.get("parent_fingerprint") == receipt.fingerprint
                    and any(r.get("order_id") is not None for r in rows)):
                raise DuplicateSendError(
                    f"a retry of this send already went (audit {path.name}); "
                    f"check the order monitor, then rebuild the proposal if needed"
                )
        for path in sorted(Path(audit_dir).glob("execution_*.jsonl")):
            header, _ = _read_audit(path)
            if (header.get("record") == "header" and header.get("dry_run") is False
                    and header.get("started_at", "") > receipt.started_at):
                raise StaleProposalError(
                    f"a later send went at {header['started_at']} (audit {path.name}); "
                    f"retrying this older one could buy twice — nothing sent"
                )

    cost_model = cost_model or TransactionCostModel()
    held = {p.ticker: int(p.shares) for p in snapshot.long_positions}
    stopped: dict[str, int] = {}
    for o in snapshot.open_trails:
        stopped[o.ticker] = stopped.get(o.ticker, 0) + o.open_qty

    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_path = audit_dir / f"retry_{now:%Y%m%d_%H%M%S}.jsonl"
    audit_fh = audit_path.open("w", encoding="utf-8")
    audit_fh.write(json.dumps({
        "record": "header", "parent_fingerprint": receipt.fingerprint,
        "account": snapshot.account, "dry_run": dry_run,
        "started_at": now.isoformat(timespec="seconds"),
    }) + "\n")
    audit_fh.flush()

    started_at = _now_iso()
    results: list[OrderResult] = []

    def _is_retryable(r: OrderResult) -> bool:
        if r.order_kind != "LMT":
            return False
        s = r.status.lower()
        return s in _RETRYABLE or (include_inactive and s == "inactive")

    candidates = [r for r in receipt.results if _is_retryable(r)]

    def _record(result: OrderResult) -> None:
        results.append(result)
        _write_audit(audit_fh, result, None)

    try:
        # Rows that pass the per-row checks, with their side and limit price.
        plan: list[tuple[OrderResult, int, str, float]] = []
        for r in candidates:
            if r.filled_qty is None:
                _record(_error_result(
                    r.ticker, r.action, "LMT", r.shares,
                    "retry refused: fill quantity unknown — refresh from IB first",
                ))
                continue
            remaining = int(r.shares) - int(r.filled_qty)
            if remaining <= 0:
                continue
            if not (r.conid and r.exchange and r.min_tick and r.account):
                _record(_error_result(
                    r.ticker, r.action, "LMT", remaining,
                    "retry refused: the original order's contract or account is not recorded",
                ))
                continue
            trade = original_trades.get(r.ticker)
            if trade is None:
                _record(_error_result(
                    r.ticker, r.action, "LMT", remaining,
                    "retry refused: no source trade found for limit-price reference",
                ))
                continue
            ib_side = "SELL" if r.action == ACTION_SELL else "BUY"
            if ib_side == "SELL":
                free = held.get(r.ticker, 0) - stopped.get(r.ticker, 0)
                if remaining > free:
                    _record(_error_result(
                        r.ticker, r.action, "LMT", remaining,
                        f"retry refused: selling {remaining} would exceed the {free} "
                        f"shares held now without a stop (long-only)",
                    ))
                    continue
            price = limit_price(trade.market_price, ib_side, limit_offset_bps, r.min_tick)
            plan.append((r, remaining, ib_side, price))

        buys = [(r, n, side, px) for r, n, side, px in plan if side == "BUY"]
        required = receipt.cash_reserve + sum(
            n * px + cost_model.calculate_trade_cost(n * px, is_buy=True)
            for _, n, _, px in buys
        )
        buys_allowed = float(snapshot.cash) + 1e-6 >= required

        for r, remaining, ib_side, price in sorted(plan, key=lambda x: x[2] != "SELL"):
            label = (f"{ib_side} {remaining} {r.ticker} @ LMT {price:.4f} DAY "
                     f"(retry of {r.shares - remaining}/{r.shares} filled; conid {r.conid} "
                     f"via {r.exchange})")

            def _result(status: str, message: str, order_id: Optional[int] = None,
                        r: OrderResult = r, remaining: int = remaining,
                        price: float = price) -> OrderResult:
                return OrderResult(
                    ticker=r.ticker, action=r.action, order_kind="LMT", shares=remaining,
                    limit_or_trail_pct=None, order_id=order_id, status=status,
                    message=message, timestamp=_now_iso(), limit_price=price,
                    conid=r.conid, exchange=r.exchange, min_tick=r.min_tick,
                    account=r.account,
                )

            if ib_side == "BUY" and not buys_allowed:
                _record(_result("ERROR", f"retry refused: cash now ${snapshot.cash:,.2f} < "
                                         f"${required:,.2f} the buys need at their limits "
                                         f"plus cost plus the reserve"))
                continue
            if dry_run:
                _record(_result("DRY_RUN", f"DRY_RUN {label}"))
                continue
            from ib_insync import Contract, LimitOrder
            order = LimitOrder(ib_side, remaining, price, tif="DAY", account=r.account)
            try:
                trade_obj = ib.placeOrder(Contract(conId=r.conid, exchange=r.exchange), order)
                ib.sleep(ack_wait_sec)
            except Exception as exc:  # noqa: BLE001 — recorded as an ERROR row
                _record(_result("ERROR", f"{label}: placeOrder failed: {exc}"))
                continue
            _record(_result(trade_obj.orderStatus.status, label,
                            getattr(trade_obj.order, "orderId", None)))
    finally:
        audit_fh.close()

    return ExecutionReceipt(
        started_at=started_at,
        finished_at=_now_iso(),
        dry_run=dry_run,
        n_trades=len(candidates),
        results=tuple(results),
        trail_results=tuple(),
        errors=tuple(),
        audit_log_path=str(audit_path),
        fingerprint=receipt.fingerprint,
        cash_reserve=receipt.cash_reserve,
    )
