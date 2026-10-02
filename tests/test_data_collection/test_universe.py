"""Tests for the rules universe and its leverage detector.

The known-set test on the archived 4,251-fund panel is the precision/recall figure
the technical document cites (section 3); it needs local data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_collection import universe as uni

ARCHIVED = Path.home() / "trade_data/ETFTrader/research/2026-09-14_archived/processed/etf_prices_adjusted_2026-09-12_manual.parquet"

KNOWN_LEVERED = ["TQQQ", "SQQQ", "UPRO", "SPXU", "SSO", "SDS", "QLD", "QID", "TNA", "TZA",
                 "SOXL", "SOXS", "TECL", "TECS", "FAS", "FAZ", "LABU", "LABD", "NAIL", "UVXY",
                 "SVXY", "TMF", "TMV", "UGL", "GLL", "NUGT", "DUST", "ERX", "ERY", "YINN",
                 "YANG", "UDOW", "SDOW", "URTY", "SRTY", "PSQ", "SH", "DOG", "RWM", "EDZ"]
KNOWN_ORDINARY = ["SPY", "QQQ", "IWM", "VTV", "SCHD", "VYM", "AGG", "TLT", "GLD", "EFA",
                  "EEM", "XLK", "XLF", "XLE", "ARKK", "XBI", "SOXX", "KRE", "VNQ", "IDV",
                  "VYMI", "DBMF", "AMLP", "NORW", "RYLD", "HDV", "SCHV", "IWD", "MGV", "VONV",
                  "DFIV", "IMCV", "JVAL", "FVAL", "DTH", "DBEU", "AVDV", "DGRO", "WDIV", "SCHY",
                  "VXUS", "EWJ", "FXI", "EWZ", "INDA", "KWEB", "TAN", "IBB", "XOP", "GDX", "EWY"]


def _panel(mult: float, n: int = 400, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=n)
    base = rng.normal(0.0004, 0.012, n)
    return pd.DataFrame({
        "SPY": 100 * np.cumprod(1 + base),
        "FUND": 100 * np.cumprod(1 + mult * base + rng.normal(0, 0.0005, n)),
        "ORD": 100 * np.cumprod(1 + 0.9 * base + rng.normal(0, 0.006, n)),
        "NEW": [np.nan] * (n - 100) + list(100 * np.cumprod(1 + base[-100:])),
    }, index=idx)


def _profiles(**classes) -> pd.DataFrame:
    rows = {t: {"name": f"{t} fund", "asset_class": c, "expense_ratio": 0.0009, "aum": 1e9, "fetched_at": ""}
            for t, c in classes.items()}
    return pd.DataFrame(rows).T


@pytest.mark.unit
@pytest.mark.parametrize("mult", [2.0, 3.0, -1.0, -3.0])
def test_regression_flags_a_synthetic_multiple(mult):
    flags = uni.regression_leverage_flags(_panel(mult))
    assert flags["FUND"] and not flags["ORD"] and not flags["SPY"]


@pytest.mark.unit
def test_name_patterns_are_issuer_qualified():
    ordinary = ["Invesco S&P Ultra Dividend Revenue ETF", "Innovator U.S. Equity Ultra Buffer ETF",
                "TappAlpha SPY Growth & Daily Income ETF", "Vanguard Short-Term Bond ETF",
                "JPMorgan Nasdaq Equity Premium Income ETF"]
    levered = ["ProShares UltraPro QQQ", "Direxion Daily GOOGL Bull 2X ETF", "ProShares Short S&P500",
               "ProShares UltraShort 20+ Year Treasury", "GraniteShares 2x Long AAPL Daily ETF",
               "Miller Value Partners Leverage ETF", "ProShares Short VIX Short-Term Futures ETF"]
    assert not [n for n in ordinary if uni.LEVERAGE_NAME_PATTERNS.search(n)]
    assert not [n for n in levered if not uni.LEVERAGE_NAME_PATTERNS.search(n)]


@pytest.mark.unit
def test_select_universe_applies_every_screen_with_reasons():
    px = _panel(2.0)
    dv = pd.DataFrame(5e6, index=px.index, columns=px.columns)
    dv["ORD"] = 1e5                                             # illiquid
    prof = _profiles(SPY="Equity", FUND="Equity", ORD="Equity", NEW="Equity")
    prof.loc["SPY", "expense_ratio"] = 0.0009
    sel = uni.select_universe(px, dv, prof)
    assert sel.tickers == ("SPY",)
    assert "levered (regression)" in sel.excluded["FUND"]
    assert sel.excluded["ORD"] == "illiquid"
    assert sel.excluded["NEW"] == "history"
    assert sel.counts["priced"] == 4 and sel.counts["cheap"] == 1


@pytest.mark.unit
def test_select_universe_rejects_non_equity_and_expensive_funds():
    px = _panel(1.0); px["FUND"] = px["ORD"] * 1.01
    dv = pd.DataFrame(5e6, index=px.index, columns=px.columns)
    prof = _profiles(SPY="Equity", FUND="Fixed Income", ORD="Equity", NEW="Equity")
    prof.loc["ORD", "expense_ratio"] = 0.0095
    sel = uni.select_universe(px, dv, prof)
    assert sel.tickers == ("SPY",)
    assert sel.excluded["FUND"] == "class=Fixed Income" and sel.excluded["ORD"] == "fee"


@pytest.mark.unit
def test_select_universe_is_point_in_time():
    px = _panel(1.0); px["FUND"] = px["ORD"] * 1.01
    dv = pd.DataFrame(5e6, index=px.index, columns=px.columns)
    prof = _profiles(SPY="Equity", FUND="Equity", ORD="Equity", NEW="Equity")
    early = uni.select_universe(px, dv, prof, asof=px.index[300])
    late = uni.select_universe(px, dv, prof)
    assert "NEW" not in early.tickers and "NEW" not in late.tickers   # 100 days < 252
    assert early.asof == px.index[300]


@pytest.mark.unit
def test_load_profiles_converts_fee_to_decimal(tmp_path):
    pd.DataFrame({"symbol": ["SPY"], "name": ["SPDR S&P 500"], "assetClass": ["Equity"],
                  "expenseRatio": [0.09], "assetsUnderManagement": [8e11],
                  "fetched_at": ["2026-09-15"]}).to_parquet(tmp_path / "p.parquet")
    prof = uni.load_profiles(tmp_path / "p.parquet")
    assert prof.loc["SPY", "expense_ratio"] == pytest.approx(0.0009)
    with pytest.raises(FileNotFoundError, match="build_fund_profiles"):
        uni.load_profiles(tmp_path / "missing.parquet")


@pytest.mark.requires_data
@pytest.mark.skipif(not ARCHIVED.exists(), reason="archived panel not present")
def test_known_set_on_the_archived_panel():
    px = pd.read_parquet(ARCHIVED)
    lev = [t for t in KNOWN_LEVERED if t in px.columns]
    ordn = [t for t in KNOWN_ORDINARY if t in px.columns]
    flags = uni.regression_leverage_flags(px[sorted(set(lev + ordn + list(uni.CANDIDATE_UNDERLYINGS)) & set(px.columns))])
    false_pos = [t for t in ordn if flags[t]]
    missed = [t for t in lev if not flags[t]]
    assert not false_pos, false_pos
    # VIX-futures funds have no candidate underlying; the name screen catches them.
    assert set(missed) <= {"UVXY", "SVXY"}, missed
    assert uni.LEVERAGE_NAME_PATTERNS.search("ProShares Ultra VIX Short-Term Futures ETF")
    assert uni.LEVERAGE_NAME_PATTERNS.search("ProShares Short VIX Short-Term Futures ETF")
