"""Backtest specification: the funds, arms and settings of one run (record 0027).

A spec is a TOML file. It is copied into the run folder, so a record's numbers
name the exact inputs they came from. Example::

    name = "factor-shortlist"
    start = "2015-11-02"
    split = "2020-01-01"          # pre / post sub-windows
    benchmark = "ACWD"
    comparator = "IWDA"           # optional second null
    risk_free = "BIL"             # Sharpe hurdle and cash holding
    offsets = [0, 5, 10, 15]      # trading days before month end
    cost_sensitivity_bps = [10.0]

    [funds.ACWD]
    fmp = "ACWD.L"
    isin = "IE00B44Z5B48"

    [[arms]]
    name = "50 IWMO / 50 IWQU"
    weights = { IWMO = 0.5, IWQU = 0.5 }

Only fixed-weight arms exist so far, which is what lets pre-flight run with
``--fixed-weights``.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_WEIGHT_TOL = 1e-9


class BacktestSpecError(ValueError):
    """The spec is malformed or inconsistent."""


@dataclass(frozen=True)
class FundSpec:
    """One fund: its name in results, its FMP symbol and its ISIN."""

    name: str
    fmp: str
    isin: str


@dataclass(frozen=True)
class ArmSpec:
    """One strategy under test: fixed long-only weights summing to at most 1."""

    name: str
    weights: dict[str, float]


@dataclass(frozen=True)
class BacktestSpec:
    """A whole run."""

    name: str
    start: pd.Timestamp
    split: pd.Timestamp
    benchmark: str
    comparator: str | None
    risk_free: str
    offsets: tuple[int, ...]
    cost_sensitivity_bps: tuple[float, ...]
    funds: dict[str, FundSpec]
    arms: tuple[ArmSpec, ...]


def parse_spec(raw: dict) -> BacktestSpec:
    """Validate a parsed TOML spec.

    Raises:
        BacktestSpecError: on a missing field, an unknown fund, a negative
            weight, weights summing above 1, or a duplicate arm name.
    """
    try:
        funds = {n: FundSpec(n, str(f["fmp"]), str(f["isin"])) for n, f in raw["funds"].items()}
        arms = tuple(ArmSpec(str(a["name"]), {k: float(v) for k, v in a["weights"].items()})
                     for a in raw["arms"])
        spec = BacktestSpec(
            name=str(raw["name"]), start=pd.Timestamp(raw["start"]),
            split=pd.Timestamp(raw["split"]), benchmark=str(raw["benchmark"]),
            comparator=raw.get("comparator"), risk_free=str(raw["risk_free"]),
            offsets=tuple(int(o) for o in raw["offsets"]),
            cost_sensitivity_bps=tuple(float(c) for c in raw.get("cost_sensitivity_bps", [])),
            funds=funds, arms=arms)
    except KeyError as exc:
        raise BacktestSpecError(f"spec is missing {exc}") from exc

    named = [spec.benchmark, spec.risk_free] + ([spec.comparator] if spec.comparator else [])
    for n in named:
        if n not in funds:
            raise BacktestSpecError(f"{n} is named but not defined under [funds]")
    if not spec.arms or not spec.offsets:
        raise BacktestSpecError("a spec needs at least one arm and one offset")
    if len({a.name for a in arms}) != len(arms):
        raise BacktestSpecError("arm names must be unique")
    for arm in arms:
        unknown = sorted(set(arm.weights) - set(funds))
        if unknown:
            raise BacktestSpecError(f"{arm.name}: unknown funds {', '.join(unknown)}")
        if any(w < 0 for w in arm.weights.values()):
            raise BacktestSpecError(f"{arm.name}: negative weight; the book is long-only")
        if sum(arm.weights.values()) > 1 + _WEIGHT_TOL:
            raise BacktestSpecError(f"{arm.name}: weights sum above 1; there is no leverage")
    return spec


def load_spec(path: Path | str) -> BacktestSpec:
    """Read and validate a spec file."""
    with open(path, "rb") as f:
        return parse_spec(tomllib.load(f))
