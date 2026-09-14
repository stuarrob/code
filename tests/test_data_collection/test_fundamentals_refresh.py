"""Tests for the app-driven fundamentals refresh (age check and guarded merge)."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from src.data_collection import issuer_fundamentals as fu
from src.portfolio.ib_state import back_project_equity_curve

pytestmark = pytest.mark.unit


def _router(frame: pd.DataFrame) -> SimpleNamespace:
    return SimpleNamespace(fetch_many=lambda tickers, parallel, max_workers: frame)


def test_age_is_unknown_when_a_fund_was_never_fetched(tmp_path):
    path = tmp_path / "f.parquet"
    pd.DataFrame({"ticker": ["VTV"], "fetched_at": ["2026-09-01T00:00:00"]}).to_parquet(path)
    now = pd.Timestamp("2026-09-11", tz="UTC")
    assert fu.fundamentals_age_days(["VTV"], path, now=now) == pytest.approx(10.0)
    assert fu.fundamentals_age_days(["VTV", "SCHD"], path, now=now) is None


def test_low_coverage_refresh_leaves_the_cache_untouched(tmp_path):
    path = tmp_path / "f.parquet"
    original = pd.DataFrame({"ticker": ["VTV"], "dividend_yield": [0.02],
                             "fetched_at": ["2026-07-10T00:00:00"]})
    original.to_parquet(path)
    empty_fetch = pd.DataFrame({"ticker": ["VTV", "SCHD"], "dividend_yield": [None, None],
                                "expense_ratio": [None, None], "pe_ratio": [None, None],
                                "pb_ratio": [None, None], "source": ["none", "none"]})
    with pytest.raises(fu.FundamentalsCoverageError, match="not overwritten"):
        fu.refresh_fundamentals_cache(["VTV", "SCHD"], path, router=_router(empty_fetch))
    assert pd.read_parquet(path).equals(original)


def test_refresh_keeps_other_funds_with_their_own_timestamp(tmp_path):
    path = tmp_path / "f.parquet"
    pd.DataFrame({"ticker": ["ZZZ"], "dividend_yield": [0.01],
                  "fetched_at": ["2026-07-10T00:00:00"]}).to_parquet(path)
    fetched = pd.DataFrame({"ticker": ["VTV"], "dividend_yield": [0.02], "expense_ratio": [0.04],
                            "pe_ratio": [None], "pb_ratio": [None], "source": ["fmp"]})
    fu.refresh_fundamentals_cache(["VTV"], path, router=_router(fetched))
    cache = pd.read_parquet(path).set_index("ticker")
    assert cache.loc["ZZZ", "fetched_at"] == "2026-07-10T00:00:00"
    assert cache.loc["VTV", "fetched_at"] > "2026-09-01"


def test_equity_curve_reads_the_adjusted_panel(tmp_path):
    """The book's back-projection uses FMP adjusted closes, not an IB price cache."""
    idx = pd.bdate_range("2026-08-03", "2026-09-11")
    pd.DataFrame({"VTV": 100.0, "SCHD": 25.0}, index=idx).to_parquet(tmp_path / "panel.parquet")
    snap = SimpleNamespace(long_positions=[SimpleNamespace(ticker="VTV", shares=10.0)],
                           timestamp=pd.Timestamp("2026-09-11T20:00:00Z"), cash=500.0)
    curve = back_project_equity_curve(snap, days=30, price_panel_path=tmp_path / "panel.parquet")
    assert not curve.empty
    assert curve["total"].iloc[-1] == pytest.approx(10 * 100.0 + 500.0)
