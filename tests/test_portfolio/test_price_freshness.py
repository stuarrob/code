"""Regression tests for the price-freshness gate added 2026-09-12.

Two failures motivated it, and they fail differently:
  - the processed matrix was 16 calendar days behind while the applet scored
    happily off it (panel-level staleness);
  - SPLG's last print inside an otherwise-fresh matrix was 2025-10-30, ten
    months old for an $80bn fund that was still being ranked (per-ticker
    staleness, invisible to any panel-level check).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.pipeline import (
    RawPriceBasisError,
    StalePriceDataError,
    _assert_prices_fresh,
    _assert_total_return_basis,
    _resolve_cached_prices,
    _stale_tickers,
    collect_prices,
)
from src.portfolio.policy import load_policy

_ARGS = dict(source="test.parquet", max_staleness_days=7, max_stale_ticker_pct=5.0)


def _panel(last_bar: pd.Timestamp, n_tickers: int = 40, n_days: int = 300) -> pd.DataFrame:
    idx = pd.bdate_range(end=last_bar, periods=n_days)
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0003, 0.01, size=(n_days, n_tickers)), axis=0),
        index=idx, columns=[f"T{i:03d}" for i in range(n_tickers)],
    )


@pytest.mark.unit
def test_fresh_panel_passes():
    _assert_prices_fresh(_panel(pd.Timestamp.today().normalize()), **_ARGS)


@pytest.mark.unit
def test_panel_16_days_stale_is_refused():
    """The actual 2026-09-12 condition: matrix 16 calendar days behind."""
    px = _panel(pd.Timestamp.today().normalize() - pd.Timedelta(days=16))
    with pytest.raises(StalePriceDataError, match="calendar days old"):
        _assert_prices_fresh(px, **_ARGS)


@pytest.mark.unit
def test_long_weekend_lag_is_tolerated():
    px = _panel(pd.Timestamp.today().normalize() - pd.Timedelta(days=4))
    _assert_prices_fresh(px, **_ARGS)


@pytest.mark.unit
def test_individual_stale_ticker_inside_a_fresh_panel_is_refused():
    """The SPLG case: file is current, one fund stopped printing months ago."""
    px = _panel(pd.Timestamp.today().normalize(), n_tickers=10)
    px.loc[px.index[-60:], "T003"] = np.nan      # 1 of 10 = 10% > 5% limit
    px.loc[px.index[-60:], "T007"] = np.nan
    with pytest.raises(StalePriceDataError, match="no print in the last"):
        _assert_prices_fresh(px, **_ARGS)


@pytest.mark.unit
def test_one_stale_ticker_within_tolerance_passes_with_a_warning(caplog):
    px = _panel(pd.Timestamp.today().normalize(), n_tickers=100)
    px.loc[px.index[-60:], "T042"] = np.nan      # 1 of 100 = 1% <= 5%
    with caplog.at_level("WARNING"):
        _assert_prices_fresh(px, **_ARGS)
    assert "stale within tolerance" in caplog.text
    assert "T042" in caplog.text


@pytest.mark.unit
def test_empty_panel_is_refused():
    with pytest.raises(StalePriceDataError, match="empty"):
        _assert_prices_fresh(pd.DataFrame(), **_ARGS)


# ────────────────────────────────────────────────────────────────
# The guard above was unreachable in the live path until 2026-09-12.
#
# collect_prices called _apply_quality_filter first, and that function ends in
# .ffill().bfill(). A forward-filled frame has no NaN left, so the per-ticker
# check saw every column as fresh no matter what the data said. A fund that
# stopped printing was handed to the factors as a flat line — which reads as
# near-zero volatility and *promotes* it on the low-volatility factor.
# ────────────────────────────────────────────────────────────────

@pytest.mark.unit
def test_stale_detection_requires_an_unfilled_frame():
    """Forward-filling erases the evidence — pin that it is not silently fine."""
    px = _panel(pd.Timestamp.today().normalize(), n_tickers=10)
    px.loc[px.index[-60:], "T003"] = np.nan
    assert "T003" in _stale_tickers(px, 7)
    # after a forward fill the same frame looks completely fresh
    assert _stale_tickers(px.ffill(), 7) == {}


@pytest.mark.unit
def test_stale_ticker_reason_reports_the_last_print():
    px = _panel(pd.Timestamp.today().normalize(), n_tickers=10)
    last_real = px.index[-31]
    px.loc[px.index[-30:], "T005"] = np.nan
    reasons = _stale_tickers(px, 7)
    assert "T005" in reasons
    assert str(last_real.date()) in reasons["T005"]


@pytest.mark.unit
def test_collect_prices_drops_a_recently_dead_fund(tmp_path):
    """End-to-end: a fund that stopped printing 20 bars ago must not be scored.

    20 bars is inside every other guard's blind spot — it passes the 10%
    missing-value quality filter and is far short of the hygiene screen's
    60-day frozen window.
    """
    last_bar = pd.Timestamp.today().normalize()
    px = _panel(last_bar, n_tickers=60, n_days=400)
    px.loc[px.index[-20:], "T042"] = np.nan
    (tmp_path).mkdir(parents=True, exist_ok=True)
    px.to_parquet(tmp_path / "etf_prices_ib.parquet")

    policy = load_policy()
    load = collect_prices(policy, processed_dir=tmp_path)

    assert "T042" in load.excluded_stale, "dead fund reached the scoring frame"
    assert "T042" not in load.prices.columns
    assert load.n_tickers == 59
    assert "20d stale" in load.excluded_stale["T042"] or "stale" in load.excluded_stale["T042"]


@pytest.mark.unit
def test_collect_prices_keeps_a_fully_fresh_panel_intact(tmp_path):
    last_bar = pd.Timestamp.today().normalize()
    px = _panel(last_bar, n_tickers=60, n_days=400)
    px.to_parquet(tmp_path / "etf_prices_ib.parquet")

    load = collect_prices(load_policy(), processed_dir=tmp_path)
    assert load.excluded_stale == {}
    assert load.n_tickers == 60


# ────────────────────────────────────────────────────────────────
# Price basis. Added 2026-09-12 after the live matrix was found to be raw FMP
# data: unadjusted forward splits put VGT at -87% in one session and the whole
# large-cap growth complex in the bottom percentile of momentum, and no
# dividend adjustment meant momentum measured price return where every
# backtest measured total return. Nothing checked the basis for five months.
# ────────────────────────────────────────────────────────────────

@pytest.mark.unit
def test_total_return_basis_accepts_a_clean_panel():
    _assert_total_return_basis(_panel(pd.Timestamp.today().normalize()), "clean.parquet")


@pytest.mark.unit
def test_raw_panel_with_unadjusted_splits_is_refused():
    px = _panel(pd.Timestamp.today().normalize(), n_tickers=40)
    # Split a tenth of the panel 8:1 on one date, unadjusted.
    for col in px.columns[:8]:
        px.loc[px.index[200:], col] = px.loc[px.index[200:], col] / 8.0
    with pytest.raises(RawPriceBasisError, match="raw, not total-return"):
        _assert_total_return_basis(px, "raw.parquet")


@pytest.mark.unit
def test_a_few_wild_funds_are_tolerated():
    """Crypto and commodity products really do move this far. Don't halt on them."""
    px = _panel(pd.Timestamp.today().normalize(), n_tickers=100)
    px.loc[px.index[200:], px.columns[0]] = px.loc[px.index[200:], px.columns[0]] * 3.0
    _assert_total_return_basis(px, "one_wild.parquet")


@pytest.mark.unit
def test_adjusted_panel_is_preferred_over_a_raw_one(tmp_path):
    """Basis beats recency: the adjusted panel wins even when a day behind."""
    today = pd.Timestamp.today().normalize()
    adjusted = _panel(today - pd.Timedelta(days=1), n_tickers=40, n_days=400)
    raw = _panel(today, n_tickers=40, n_days=400)
    adjusted.to_parquet(tmp_path / "etf_prices_adjusted.parquet")
    raw.to_parquet(tmp_path / "etf_prices_ib.parquet")
    assert _resolve_cached_prices(tmp_path).name == "etf_prices_adjusted.parquet"


@pytest.mark.unit
def test_raw_panel_is_used_only_when_no_adjusted_panel_exists(tmp_path):
    raw = _panel(pd.Timestamp.today().normalize(), n_tickers=40, n_days=400)
    raw.to_parquet(tmp_path / "etf_prices_ib.parquet")
    assert _resolve_cached_prices(tmp_path).name == "etf_prices_ib.parquet"
