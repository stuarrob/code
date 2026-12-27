"""Strategy policy: the fixed funds, their target weights and the risk settings.

Single source of truth for what the portfolio holds and how it is kept there.
Loaded once at applet start-up from a TOML file (default:
`configs/etf_smart_beta.toml`) and passed as a frozen dataclass into the
deterministic `src/` core. Changing the strategy means editing the TOML and
reloading, never editing code.

Per ADR-0001: the deterministic core decides; the LLM only narrates.
This file is the deterministic core's input contract.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "configs" / "etf_smart_beta.toml"

# Target weights must sum to 1.0 within this tolerance.
_WEIGHT_SUM_TOLERANCE = 1e-6
# ISO 6166: two-letter country code, nine alphanumerics, one check digit.
_ISIN_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


@dataclass(frozen=True)
class Fund:
    """One exchange-traded fund the strategy prices or holds.

    Attributes:
        ticker: IB symbol, the key positions and orders use (e.g. "ACWD").
        name: fund name as the issuer publishes it.
        isin: ISIN, the identifier to trade by (LSE tickers clash with US ones).
        fmp_symbol: FMP price-series symbol (e.g. "ACWD.L" for the LSE USD line).
    """

    ticker: str
    name: str
    isin: str
    fmp_symbol: str

    def __post_init__(self) -> None:
        if not self.ticker or not self.fmp_symbol:
            raise ValueError(f"Fund needs a ticker and an fmp_symbol (got {self!r})")
        if not _ISIN_PATTERN.match(self.isin):
            raise ValueError(f"{self.ticker}: malformed ISIN {self.isin!r}")


@dataclass(frozen=True)
class Holding:
    """A target fund and its share of the strategy book.

    Attributes:
        fund: the fund.
        weight: target fraction of the investable book, in (0, 1].
    """

    fund: Fund
    weight: float

    def __post_init__(self) -> None:
        if not 0.0 < self.weight <= 1.0:
            raise ValueError(f"{self.fund.ticker}: weight must be in (0, 1] (got {self.weight})")


@dataclass(frozen=True)
class SmartBetaPolicy:
    """The strategy's settings.

    Attributes:
        name: free-text label (e.g. 'global-beta-ucits').
        version: policy schema version, bumped on breaking changes.
        holdings: target funds; weights sum to 1.0, tickers unique.
        benchmark: mandate benchmark; its trading days define the price calendar.
        cash_sleeve: optional fund held as cash (a short Treasury fund). A
            rebalance never trades it and the strategy book excludes it.
        drift_threshold: absolute deviation of any fund's weight from target
            that triggers a rebalance (0.05 = 5 percentage points).
        trailing_stop_pct: trailing stop distance from high (0.10 = 10%). Zero
            means no stop: none is attached to buys and every existing stop is
            cancelled at the next run.
        cash_reserve: minimum USD cash to keep unallocated.
    """

    name: str
    version: int
    holdings: tuple[Holding, ...]
    benchmark: Fund
    drift_threshold: float
    trailing_stop_pct: float
    cash_reserve: float
    cash_sleeve: Fund | None = None

    def __post_init__(self) -> None:
        if not self.holdings:
            raise ValueError("policy needs at least one holding")
        tickers = [h.fund.ticker for h in self.holdings]
        if len(set(tickers)) != len(tickers):
            raise ValueError(f"duplicate holding tickers: {tickers}")
        if self.cash_sleeve is not None and self.cash_sleeve.ticker in tickers:
            raise ValueError(f"cash sleeve {self.cash_sleeve.ticker} is also a holding")
        total = sum(h.weight for h in self.holdings)
        if abs(total - 1.0) > _WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"holding weights must sum to 1.0 (got {total:.6f})")
        if not 0.0 < self.drift_threshold < 1.0:
            raise ValueError(f"drift_threshold must be in (0, 1) (got {self.drift_threshold})")
        if not 0.0 <= self.trailing_stop_pct < 1.0:
            raise ValueError(f"trailing_stop_pct must be in [0, 1) (got {self.trailing_stop_pct})")
        if self.cash_reserve < 0:
            raise ValueError(f"cash_reserve must be >= 0 (got {self.cash_reserve})")

    @property
    def funds(self) -> tuple[Fund, ...]:
        """Every fund the strategy prices, once each: holdings, benchmark, cash sleeve.

        The benchmark may also be a holding (a pure index strategy); it is then
        listed once.
        """
        sleeve = (self.cash_sleeve,) if self.cash_sleeve is not None else ()
        out: list[Fund] = []
        for fund in tuple(h.fund for h in self.holdings) + (self.benchmark,) + sleeve:
            if fund.ticker not in {f.ticker for f in out}:
                out.append(fund)
        return tuple(out)


def _fund(raw: dict) -> Fund:
    return Fund(ticker=raw["ticker"], name=raw["name"], isin=raw["isin"],
                fmp_symbol=raw["fmp_symbol"])


def load_policy(path: Path | str | None = None) -> SmartBetaPolicy:
    """Load a SmartBetaPolicy from a TOML file.

    Args:
        path: Optional override; defaults to `configs/etf_smart_beta.toml`
            at the repo root.

    Returns:
        Frozen, validated SmartBetaPolicy.

    Raises:
        FileNotFoundError: If the policy file does not exist.
        ValueError: If any policy field fails validation.
        KeyError: If a required field is missing from the TOML.
    """
    policy_path = Path(path) if path is not None else DEFAULT_POLICY_PATH
    if not policy_path.exists():
        raise FileNotFoundError(f"Policy file not found: {policy_path}")

    with open(policy_path, "rb") as f:
        raw = tomllib.load(f)

    return SmartBetaPolicy(
        name=raw["meta"]["name"],
        version=raw["meta"]["version"],
        holdings=tuple(Holding(fund=_fund(h), weight=h["weight"]) for h in raw["holdings"]),
        benchmark=_fund(raw["benchmark"]),
        drift_threshold=raw["rebalance"]["drift_threshold"],
        trailing_stop_pct=raw["risk"]["trailing_stop_pct"],
        cash_reserve=raw["risk"]["cash_reserve"],
        cash_sleeve=_fund(raw["cash_sleeve"]) if "cash_sleeve" in raw else None,
    )
