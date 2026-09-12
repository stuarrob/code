"""Tests for the corrected risk metrics, including the two 2026-09-12 defects.

The defects being pinned:
  1. Sharpe must use the SAME risk-free basis for every series compared. The old
     diagnostics subtracted a flat 4%/yr from the strategy and nothing from the
     benchmark; because the penalty is rf/sigma, that handicapped the
     lower-volatility series.
  2. Downside deviation is the RMS shortfall below the target over the FULL
     sample, not ``std()`` of the negative observations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting.risk_metrics import (
    TRADING_DAYS,
    capm,
    downside_deviation,
    information_ratio,
    scale_to_volatility,
    sharpe,
    sortino,
    summarise,
    volatility,
)


def _series(vals) -> pd.Series:
    return pd.Series(vals, index=pd.bdate_range("2020-01-01", periods=len(vals)))


@pytest.mark.unit
def test_sharpe_zero_rf_matches_hand_calculation():
    r = _series([0.01, -0.005, 0.02, 0.0, -0.01] * 60)
    expected = r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    assert sharpe(r, None) == pytest.approx(expected)


@pytest.mark.unit
def test_flat_rf_penalises_low_volatility_series_more():
    """The defect that produced the wrong strategy-vs-SPY comparison."""
    rng = np.random.default_rng(4)
    lowvol = _series(rng.normal(0.0004, 0.0075, 1500))    # ~12% annualised
    highvol = _series(rng.normal(0.0004, 0.0108, 1500))   # ~17% annualised
    pen_low = sharpe(lowvol, None) - sharpe(lowvol, 0.04)
    pen_high = sharpe(highvol, None) - sharpe(highvol, 0.04)
    # Both penalised, but the low-vol series much more: penalty ~ rf/sigma
    assert pen_low > pen_high > 0
    assert pen_low / pen_high == pytest.approx(
        volatility(highvol) / volatility(lowvol), rel=0.05
    )


@pytest.mark.unit
def test_downside_deviation_counts_full_sample_not_only_losses():
    # Two losses of -1% in a 100-day sample, rest flat.
    vals = [0.0] * 98 + [-0.01, -0.01]
    r = _series(vals)
    # Correct: sqrt(mean(min(r,0)^2)) = sqrt((2 * 1e-4)/100)
    expected = np.sqrt(2 * 1e-4 / 100) * np.sqrt(TRADING_DAYS)
    assert downside_deviation(r, None) == pytest.approx(expected)
    # The old formulation, std() of the two negatives, is 0 here — and would
    # have made Sortino infinite.
    assert r[r < 0].std(ddof=1) == pytest.approx(0.0)


@pytest.mark.unit
def test_sortino_is_finite_when_all_losses_are_equal():
    r = _series([0.0] * 98 + [-0.01, -0.01])
    assert np.isfinite(sortino(r, None))


@pytest.mark.unit
def test_sortino_exceeds_sharpe_for_positively_skewed_returns():
    # Many small losses, a few large gains: downside deviation < total vol.
    vals = ([-0.002] * 90 + [0.05] * 10) * 15
    r = _series(vals)
    assert sortino(r, None) > sharpe(r, None)


@pytest.mark.unit
def test_capm_recovers_known_alpha_and_beta():
    rng = np.random.default_rng(11)
    n = 2000
    mkt = _series(rng.normal(0.0004, 0.011, n))
    true_beta, true_alpha_daily = 0.75, 0.0002
    strat = true_alpha_daily + true_beta * mkt + _series(rng.normal(0, 0.004, n))
    res = capm(strat, mkt, rf=None)
    assert res.beta == pytest.approx(true_beta, abs=0.05)
    assert res.alpha_annual == pytest.approx(true_alpha_daily * TRADING_DAYS, abs=0.02)
    assert res.alpha_t > 2.0
    assert res.n_obs == n and res.nw_lags > 0


@pytest.mark.unit
def test_capm_finds_no_alpha_when_there_is_none():
    rng = np.random.default_rng(12)
    n = 2000
    mkt = _series(rng.normal(0.0004, 0.011, n))
    strat = 0.9 * mkt + _series(rng.normal(0, 0.004, n))
    res = capm(strat, mkt, rf=None)
    assert abs(res.alpha_t) < 2.0


@pytest.mark.unit
def test_rf_series_and_equivalent_flat_rate_agree():
    r = _series(np.random.default_rng(5).normal(0.0004, 0.009, 800))
    flat = 0.03
    as_series = pd.Series(flat / TRADING_DAYS, index=r.index)
    assert sharpe(r, flat) == pytest.approx(sharpe(r, as_series))


@pytest.mark.unit
def test_scale_to_volatility_hits_the_target():
    r = _series(np.random.default_rng(6).normal(0.0004, 0.009, 900))
    scaled = scale_to_volatility(r, 0.17)
    assert volatility(scaled) == pytest.approx(0.17, rel=1e-9)
    # Scaling is Sharpe-neutral with zero rf.
    assert sharpe(scaled, None) == pytest.approx(sharpe(r, None), rel=1e-9)


@pytest.mark.unit
def test_information_ratio_zero_against_itself():
    r = _series(np.random.default_rng(7).normal(0.0004, 0.009, 500))
    assert np.isnan(information_ratio(r, r))


@pytest.mark.unit
def test_summarise_is_internally_consistent():
    r = _series(np.random.default_rng(8).normal(0.0005, 0.01, 1200))
    s = summarise(r, 0.02)
    assert s.n_obs == 1200
    assert s.vol == pytest.approx(volatility(r))
    assert s.sharpe == pytest.approx(sharpe(r, 0.02))
    assert s.max_dd < 0
