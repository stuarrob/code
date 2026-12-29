"""Unit tests for the strategy policy loader.

The policy names the funds the account holds. These tests pin its schema and
validation so a bad TOML file cannot silently drive a live trade.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from src.portfolio.policy import DEFAULT_POLICY_PATH, Fund, load_policy

pytestmark = pytest.mark.unit

VALID_TOML = """
[meta]
name = "test-policy"
version = 2

[[holdings]]
ticker = "IWMO"
name = "World Momentum"
isin = "IE00BP3QZ825"
fmp_symbol = "IWMO.L"
weight = 0.5

[[holdings]]
ticker = "IWQU"
name = "World Quality"
isin = "IE00BP3QZ601"
fmp_symbol = "IWQU.L"
weight = 0.5

[benchmark]
ticker = "ACWD"
name = "ACWI"
isin = "IE00B44Z5B48"
fmp_symbol = "ACWD.L"

[rebalance]
drift_threshold = 0.05

[risk]
trailing_stop_pct = 0.0
cash_reserve = 30000
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "policy.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_shipped_policy_is_the_operator_strategy():
    """Pins record 0031: equal thirds, ACWD benchmark, no cash sleeve, $30k reserve, no stop."""
    policy = load_policy(DEFAULT_POLICY_PATH)
    assert [(h.fund.ticker, h.fund.isin, h.fund.fmp_symbol, h.weight) for h in policy.holdings] == [
        ("IWMO", "IE00BP3QZ825", "IWMO.L", 0.333333),
        ("IWQU", "IE00BP3QZ601", "IWQU.L", 0.333333),
        ("IWVL", "IE00BP3QZB59", "IWVL.L", 0.333334)]
    assert (policy.benchmark.ticker, policy.benchmark.isin) == ("ACWD", "IE00B44Z5B48")
    assert [f.ticker for f in policy.funds] == ["IWMO", "IWQU", "IWVL", "ACWD"]
    assert policy.drift_threshold == 0.05
    assert policy.trailing_stop_pct == 0.0
    assert policy.cash_sleeve is None
    assert policy.cash_reserve == 30_000


def test_cash_sleeve_cannot_also_be_a_holding(tmp_path):
    sleeve = '\n[cash_sleeve]\nticker = "IWMO"\nname = "x"\nisin = "IE00BYXPSP02"\nfmp_symbol = "X.L"\n'
    with pytest.raises(ValueError, match="also a holding"):
        load_policy(_write(tmp_path, VALID_TOML + sleeve))


def test_funds_lists_holdings_then_benchmark(tmp_path):
    policy = load_policy(_write(tmp_path, VALID_TOML))
    assert [f.ticker for f in policy.funds] == ["IWMO", "IWQU", "ACWD"]


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_policy(tmp_path / "absent.toml")


@pytest.mark.parametrize("old, new, match", [
    ("weight = 0.5\n\n[benchmark]", "weight = 0.6\n\n[benchmark]", "sum to 1.0"),
    ('ticker = "IWQU"', 'ticker = "IWMO"', "duplicate"),
    ('isin = "IE00BP3QZ601"', 'isin = "IE00BP3QZ60"', "ISIN"),
    ("drift_threshold = 0.05", "drift_threshold = 0.0", "drift_threshold"),
    ("trailing_stop_pct = 0.0", "trailing_stop_pct = 1.0", "trailing_stop_pct"),
    ("cash_reserve = 30000", "cash_reserve = -1", "cash_reserve"),
])
def test_invalid_policy_is_refused(tmp_path, old, new, match):
    assert VALID_TOML.count(old) == 1
    with pytest.raises(ValueError, match=match):
        load_policy(_write(tmp_path, VALID_TOML.replace(old, new)))


def test_missing_required_field_raises(tmp_path):
    with pytest.raises(KeyError):
        load_policy(_write(tmp_path, VALID_TOML.replace('fmp_symbol = "ACWD.L"\n', "")))


def test_policy_is_frozen(tmp_path):
    policy = load_policy(_write(tmp_path, VALID_TOML))
    with pytest.raises(FrozenInstanceError):
        policy.cash_reserve = 0  # type: ignore[misc]


def test_fund_needs_symbols():
    with pytest.raises(ValueError, match="fmp_symbol"):
        Fund(ticker="IWMO", name="x", isin="IE00BP3QZ825", fmp_symbol="")
