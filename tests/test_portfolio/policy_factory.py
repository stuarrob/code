"""Builds a valid SmartBetaPolicy for tests that only need its risk settings."""

from __future__ import annotations

from src.portfolio.policy import Fund, Holding, SmartBetaPolicy

# Two funds with valid-format ISINs; tests that need specific tickers pass their own.
_DEFAULT_TICKERS = ("AAA", "BBB")


def _fund(ticker: str) -> Fund:
    return Fund(ticker=ticker, name=f"{ticker} test fund", isin="IE0000000001",
                fmp_symbol=f"{ticker}.L")


def make_policy(*, drift: float = 0.05, trail: float = 0.10, cash_reserve: float = 0.0,
                tickers: tuple[str, ...] = _DEFAULT_TICKERS,
                weights: tuple[float, ...] | None = None,
                name: str = "test-policy") -> SmartBetaPolicy:
    """Policy holding ``tickers`` (equal weight unless ``weights``) against benchmark BMK."""
    w = weights if weights is not None else tuple(1.0 / len(tickers) for _ in tickers)
    return SmartBetaPolicy(
        name=name, version=2,
        holdings=tuple(Holding(_fund(t), x) for t, x in zip(tickers, w)),
        benchmark=_fund("BMK"),
        drift_threshold=drift, trailing_stop_pct=trail, cash_reserve=cash_reserve,
    )
