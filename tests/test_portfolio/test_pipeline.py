"""Unit tests for src.portfolio.pipeline.

The pipeline is the deterministic core the applet drives — these tests
pin the shape and invariants of every stage on a small synthetic universe
so the applet cannot silently drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.pipeline import (
    PriceLoad,
    ScoringResult,
    collect_prices,
    optimize_portfolio,
    portfolio_hhi,
    portfolio_volatility,
    score_factors,
)
from src.portfolio.policy import load_policy


@pytest.fixture
def policy():
    return load_policy()


@pytest.fixture
def synthetic_prices():
    """500 days x 60 tickers of correlated random-walk prices, ending today.

    The window ends on the most recent business day rather than a fixed date so
    the frame stays FRESH as the calendar moves. ``collect_prices`` now enforces
    a staleness gate (added 2026-09-12 after the live matrix was found 16 days
    behind), and a fixture pinned to 2023 would trip that gate — making these
    tests fail for a reason that has nothing to do with what they check, which
    is cache-file priority and ticker counts.
    """
    np.random.seed(42)
    dates = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=500)
    n = 60
    tickers = [f"ETF{i:03d}" for i in range(n)]
    drift = np.random.uniform(0.0001, 0.0006, n)
    vol = np.random.uniform(0.008, 0.020, n)
    returns = np.random.randn(500, n) * vol + drift
    prices = pd.DataFrame(
        100 * (1 + returns).cumprod(axis=0),
        index=dates,
        columns=tickers,
    )
    return prices


# ────────────────────────────────────────────────────────────────
# collect_prices
# ────────────────────────────────────────────────────────────────

@pytest.mark.unit
def test_collect_prices_reads_the_adjusted_panel(tmp_path, policy, synthetic_prices):
    synthetic_prices.to_parquet(tmp_path / "etf_prices_adjusted.parquet")
    load = collect_prices(policy, processed_dir=tmp_path)
    assert isinstance(load, PriceLoad)
    assert load.source == "etf_prices_adjusted.parquet"
    assert load.n_tickers == synthetic_prices.shape[1]
    assert load.start_date <= load.end_date


@pytest.mark.unit
def test_collect_prices_missing_directory_raises(tmp_path, policy):
    with pytest.raises(FileNotFoundError, match="No price panel"):
        collect_prices(policy, processed_dir=tmp_path / "empty")


@pytest.mark.unit
def test_collect_prices_rejects_tiny_universe(tmp_path, policy):
    """Fewer than 20 usable tickers means we cannot score — raise clearly."""
    tiny = pd.DataFrame(
        np.random.rand(300, 10) + 100,
        index=pd.bdate_range("2024-01-01", periods=300),
        columns=[f"T{i}" for i in range(10)],
    )
    tiny.to_parquet(tmp_path / "etf_prices_adjusted.parquet")
    with pytest.raises(ValueError, match="too small to score"):
        collect_prices(policy, processed_dir=tmp_path)


# ────────────────────────────────────────────────────────────────
# score_factors
# ────────────────────────────────────────────────────────────────

@pytest.mark.unit
def test_score_factors_returns_all_active_factors(policy, synthetic_prices):
    scoring = score_factors(synthetic_prices, policy, use_curated=False)
    # No expense ratios provided → value dropped, weights redistribute.
    assert set(scoring.active_weights.keys()) == {"momentum", "quality", "volatility"}
    assert abs(sum(scoring.active_weights.values()) - 1.0) < 1e-6
    assert set(scoring.factor_scores.columns) == {"momentum", "quality", "volatility"}


@pytest.mark.unit
def test_score_factors_includes_value_when_expense_ratios_provided(policy, synthetic_prices):
    expense = pd.Series(
        np.random.uniform(0.0005, 0.007, len(synthetic_prices.columns)),
        index=synthetic_prices.columns,
    )
    scoring = score_factors(synthetic_prices, policy, expense_ratios=expense, use_curated=False)
    assert "value" in scoring.active_weights
    assert "value" in scoring.factor_scores.columns
    # With value present, weights match the policy exactly.
    assert scoring.active_weights == policy.factor_weights.as_dict()


@pytest.mark.unit
def test_score_factors_universe_excludes_none(policy, synthetic_prices):
    """A synthetic universe with no leveraged tickers should survive intact."""
    scoring = score_factors(synthetic_prices, policy, use_curated=False)
    assert len(scoring.universe) == synthetic_prices.shape[1]


@pytest.mark.unit
def test_score_factors_missing_expense_ratios_imputed(policy, synthetic_prices):
    """Partial expense ratios (some NaN) should not drop the value factor —
    NaN entries fall back to the median."""
    expense = pd.Series(
        np.random.uniform(0.0005, 0.007, len(synthetic_prices.columns)),
        index=synthetic_prices.columns,
    )
    expense.iloc[:20] = np.nan  # 20 unknowns
    scoring = score_factors(synthetic_prices, policy, expense_ratios=expense, use_curated=False)
    assert "value" in scoring.active_weights


# ────────────────────────────────────────────────────────────────
# optimize_portfolio
# ────────────────────────────────────────────────────────────────

@pytest.mark.unit
def test_optimize_rankbased_returns_target_positions(policy, synthetic_prices):
    scoring = score_factors(synthetic_prices, policy, use_curated=False)
    weights = optimize_portfolio(scoring, synthetic_prices, policy, optimizer_type="rankbased")
    assert len(weights) == policy.num_positions
    assert abs(weights.sum() - 1.0) < 1e-6
    assert (weights >= 0).all()


@pytest.mark.unit
def test_optimize_rejects_unknown_optimizer(policy, synthetic_prices):
    scoring = score_factors(synthetic_prices, policy, use_curated=False)
    with pytest.raises(ValueError, match="Unknown optimizer_type"):
        optimize_portfolio(scoring, synthetic_prices, policy, optimizer_type="bogus")


@pytest.mark.unit
def test_optimize_simple_returns_target_positions(policy, synthetic_prices):
    scoring = score_factors(synthetic_prices, policy, use_curated=False)
    weights = optimize_portfolio(scoring, synthetic_prices, policy, optimizer_type="simple")
    assert len(weights) == policy.num_positions
    assert abs(weights.sum() - 1.0) < 1e-6


# ────────────────────────────────────────────────────────────────
# portfolio_volatility / portfolio_hhi
# ────────────────────────────────────────────────────────────────

@pytest.mark.unit
def test_portfolio_volatility_positive_finite(policy, synthetic_prices):
    scoring = score_factors(synthetic_prices, policy, use_curated=False)
    weights = optimize_portfolio(scoring, synthetic_prices, policy)
    vol = portfolio_volatility(weights, synthetic_prices)
    assert vol == vol  # not NaN
    assert 0.0 < vol < 1.0


@pytest.mark.unit
def test_portfolio_hhi_bounds(policy, synthetic_prices):
    scoring = score_factors(synthetic_prices, policy, use_curated=False)
    weights = optimize_portfolio(scoring, synthetic_prices, policy)
    hhi = portfolio_hhi(weights)
    equal_weight_hhi = 1.0 / policy.num_positions
    assert equal_weight_hhi <= hhi <= 1.0


@pytest.mark.unit
def test_portfolio_volatility_nan_when_ticker_missing(policy, synthetic_prices):
    """If one target ticker has no price series, vol is NaN, not a lie."""
    scoring = score_factors(synthetic_prices, policy, use_curated=False)
    weights = optimize_portfolio(scoring, synthetic_prices, policy)
    # Rename one column in prices so the ticker is not found.
    prices_short = synthetic_prices.rename(columns={weights.index[0]: "ZZZ_MISSING"})
    vol = portfolio_volatility(weights, prices_short)
    assert vol != vol  # NaN
