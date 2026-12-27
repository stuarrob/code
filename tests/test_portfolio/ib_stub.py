"""An ib_insync-shaped stub for the order path. Never touches a broker.

Records every cancel and placement in order (and contract lookups apart), so tests can pin
exact payloads. Contracts come from a registry keyed by ticker: policy funds
are found by symbol (LSEETF, USD), held positions by contract id.
"""

from __future__ import annotations

import zlib
from types import SimpleNamespace
from typing import Optional

TEST_ISIN = "IE0000000001"  # the ISIN policy_factory gives every test fund


_TICKER_BY_CONID: dict[int, str] = {}


def conid_for(ticker: str) -> int:
    """A stable fake IB contract id per ticker (remembered for reverse lookup)."""
    conid = zlib.crc32(ticker.encode()) % 900_000_000 + 1
    _TICKER_BY_CONID[conid] = ticker
    return conid


class _Status:
    def __init__(self, status: str, filled: float = 0.0, avg: float = 0.0) -> None:
        self.status, self.filled, self.avgFillPrice = status, filled, avg
        self.remaining = 0.0


class _Order:
    def __init__(self, perm: int = 0) -> None:
        self.permId, self.orderId = perm, perm


class _Trade:
    def __init__(self, order, status: _Status, contract=None) -> None:
        self.order, self.orderStatus, self.contract = order, status, contract


class StubIB:
    """Minimal IB: contract details, placement, stop cancels, sleep.

    Args:
        registry: ``{ticker: {conid, currency, isin, min_tick, sec_type}}``
            overrides; any other ticker gets a USD stock with ``TEST_ISIN``.
        working: perm ids of open stops this client can cancel.
        uncancellable: perm ids whose cancel IB ignores.
        dead: ``(ticker, side)`` pairs IB rejects (status Inactive).
        unfilled: ``(ticker, side)`` pairs that rest unfilled (Submitted).
        partial: ``{(ticker, side): shares}`` filled before resting.
        fail_on: tickers whose placeOrder raises.
    """

    def __init__(self, registry: Optional[dict] = None, working=(), uncancellable=(),
                 dead=(), unfilled=(), partial: Optional[dict] = None, fail_on=()) -> None:
        self.registry = registry or {}
        self.events: list[tuple] = []   # cancels and placements, in order
        self.lookups: list[str] = []      # tickers whose contract details were asked for
        self.place_calls: list[tuple] = []
        self.sleeps: list[float] = []
        self.working = {p: _Trade(_Order(p), _Status("PreSubmitted")) for p in working}
        self.uncancellable, self.dead = set(uncancellable), set(dead)
        self.unfilled, self.partial = set(unfilled), dict(partial or {})
        self.fail_on = set(fail_on)
        self.next_id = 1000

    def _entry(self, ticker: str) -> dict:
        base = {"conid": conid_for(ticker), "currency": "USD", "isin": TEST_ISIN,
                "min_tick": 0.01, "sec_type": "STK"}
        return {**base, **self.registry.get(ticker, {})}

    def _ticker_of(self, conid: int) -> str:
        for ticker in self.registry:
            if self._entry(ticker)["conid"] == conid:
                return ticker
        return _TICKER_BY_CONID[conid]

    def reqContractDetails(self, spec) -> list:
        if getattr(spec, "conId", 0):
            ticker = self._ticker_of(spec.conId)
        else:
            ticker = spec.symbol
        e = self._entry(ticker)
        self.lookups.append(ticker)
        if getattr(spec, "currency", "") and spec.currency != e["currency"]:
            return []  # IB finds no such line
        contract = SimpleNamespace(conId=e["conid"], symbol=ticker, secType=e["sec_type"],
                                   currency=e["currency"])
        sec_ids = [SimpleNamespace(tag="ISIN", value=e["isin"])] if e["isin"] else []
        return [SimpleNamespace(contract=contract, secIdList=sec_ids, minTick=e["min_tick"])]

    def reqOpenOrders(self):
        return list(self.working.values())

    def cancelOrder(self, order) -> None:
        self.events.append(("cancel", order.permId))
        if order.permId not in self.uncancellable:
            self.working[order.permId].orderStatus.status = "Cancelled"

    def placeOrder(self, contract, order):
        ticker = self._ticker_of(contract.conId)
        if ticker in self.fail_on:
            raise RuntimeError(f"stub failure on {ticker}")
        order.orderId, self.next_id = self.next_id, self.next_id + 1
        qty = int(order.totalQuantity)
        self.events.append(("place", ticker, order.action, qty, order.orderType))
        self.place_calls.append((contract, order))
        key = (ticker, order.action)
        if key in self.dead:
            status = _Status("Inactive")
        elif order.orderType == "TRAIL":
            status = _Status("PreSubmitted")
        elif key in self.partial:
            status = _Status("Submitted", self.partial[key], order.lmtPrice)
        elif key in self.unfilled:
            status = _Status("Submitted")
        else:
            status = _Status("Filled", qty, order.lmtPrice)
        return _Trade(order, status, contract)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)

