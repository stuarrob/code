"""Known-answer tests for the backtest engine and metrics (record 0027)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import (
    MAX_FFILL_SESSIONS,
    BacktestDataError,
    decision_dates,
    prepare_prices,
    risk_free_returns,
    run_staggered,
    simulate,
    target_schedule,
)
from src.backtesting.metrics import ANN, block_bootstrap, performance, rolling_win_share
from src.backtesting.strategies import fixed_weights

pytestmark = pytest.mark.unit

DAYS = pd.bdate_range("2021-01-01", "2021-04-30")


def _flat(**overrides: pd.Series) -> pd.DataFrame:
    """Prices of 100 for A, B and CASH, with per-fund overrides."""
    px = pd.DataFrame(100.0, index=DAYS, columns=["A", "B", "CASH"])
    for k, v in overrides.items():
        px[k] = v
    return px


def test_strategy_sees_only_prices_up_to_the_decision():
    seen: dict[pd.Timestamp, pd.Timestamp] = {}

    def spy(date, prices):
        seen[date] = prices.index.max()
        return pd.Series({"A": 1.0})

    dates = decision_dates(DAYS, 0)
    target_schedule(spy, _flat(), dates)
    assert seen and all(last == d for d, last in seen.items())


def test_decision_dates_count_back_from_month_end():
    assert decision_dates(DAYS, 0)[0] == pd.Timestamp("2021-01-29")
    assert decision_dates(DAYS, 2)[0] == pd.Timestamp("2021-01-27")


def test_trade_at_next_close_then_drift_then_rebalance_cost():
    # A rises 10% on 2021-03-01; decisions at month-end hold 50 A / 50 B.
    a = pd.Series(100.0, index=DAYS)
    a.loc["2021-03-01":] = 110.0
    px = _flat(A=a)
    rets = px.pct_change(fill_method=None)
    w = target_schedule(fixed_weights({"A": 0.5, "B": 0.5}), px, decision_dates(DAYS, 0))
    out = simulate(w, rets, pd.Timestamp("2021-02-01"), cost_bps=10.0, cash="CASH")

    # The 01-29 decision is bought at the 02-01 close: the opening cost only.
    assert out.iloc[0] == pytest.approx(-1.0 * 10e-4)
    # The 02-26 decision trades at the 03-01 close: that day's +10% on A is earned
    # on the old 50/50 book (+5%), then the drifted book (0.5238 / 0.4762) is
    # rebalanced at cost on 2 x 0.0238 of turnover.
    drifted_a = 0.55 / 1.05
    turnover = 2 * (drifted_a - 0.5)
    assert out.loc["2021-03-01"] == pytest.approx(0.05 - turnover * 10e-4)
    # No return on flat days.
    assert out.loc["2021-03-02"] == pytest.approx(0.0)


def test_unused_weight_is_held_as_cash_and_trading_it_costs():
    # 50 A / 50 cash. A rises 10% on 03-01, the day the 02-26 decision trades.
    a = pd.Series(100.0, index=DAYS)
    a.loc["2021-03-01":] = 110.0
    px = _flat(A=a)
    w = target_schedule(fixed_weights({"A": 0.5}), px, decision_dates(DAYS, 0))
    out = simulate(w, px.pct_change(fill_method=None), pd.Timestamp("2021-02-01"), 10.0, "CASH")
    assert out.iloc[0] == pytest.approx(-1.0 * 10e-4)        # the cash half is bought too
    drift = 0.55 / 1.05 - 0.5                                  # A over, cash under, equally
    assert out.loc["2021-03-01"] == pytest.approx(0.05 - 2 * drift * 10e-4)


def test_a_start_on_a_decision_day_is_bought_that_day():
    start = pd.Timestamp("2021-02-26")                         # an offset-0 decision day
    out = run_staggered(fixed_weights({"A": 1.0}), _flat(), start, 5.0, "CASH", (0,))
    assert out.index[0] == start


def test_a_gap_in_the_risk_free_rate_halts():
    cash = pd.Series(100.0, index=DAYS)
    cash.loc["2021-03-01":"2021-03-31"] = np.nan
    assert risk_free_returns(_flat(), "CASH", DAYS[1]).eq(0.0).all()
    with pytest.raises(BacktestDataError, match="risk-free CASH"):
        risk_free_returns(_flat(CASH=cash), "CASH", DAYS[1])


def test_staggered_is_the_mean_of_the_tranches():
    rng = np.random.default_rng(0)
    px = _flat(A=pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, len(DAYS))), index=DAYS))
    strat = fixed_weights({"A": 0.6, "B": 0.4})
    start = pd.Timestamp("2021-02-01")
    one = run_staggered(strat, px, start, 5.0, "CASH", (0,))
    two = run_staggered(strat, px, start, 5.0, "CASH", (3,))
    both = run_staggered(strat, px, start, 5.0, "CASH", (0, 3))
    pd.testing.assert_series_equal(both, (one + two) / 2, check_names=False)


def test_negative_or_levered_weights_are_refused():
    with pytest.raises(BacktestDataError, match="long-only"):
        target_schedule(fixed_weights({"A": -0.1}), _flat(), decision_dates(DAYS, 0))
    with pytest.raises(BacktestDataError, match="no leverage"):
        target_schedule(fixed_weights({"A": 0.7, "B": 0.4}), _flat(), decision_dates(DAYS, 0))


def test_a_held_fund_with_no_return_halts_the_run():
    a = pd.Series(100.0, index=DAYS)
    a.loc["2021-03-01":"2021-03-31"] = np.nan
    px = _flat(A=a)
    w = target_schedule(fixed_weights({"A": 1.0}), px, decision_dates(DAYS, 0))
    with pytest.raises(BacktestDataError, match="no return for held A"):
        simulate(w, px.pct_change(fill_method=None), DAYS[1], 5.0, "CASH")


def test_prepare_prices_fills_short_gaps_only_and_needs_the_calendar():
    a = pd.Series(100.0, index=DAYS)
    a.iloc[10:10 + MAX_FFILL_SESSIONS + 1] = np.nan
    out = prepare_prices(_flat(A=a), "B")
    assert out["A"].iloc[10:10 + MAX_FFILL_SESSIONS].notna().all()
    assert np.isnan(out["A"].iloc[10 + MAX_FFILL_SESSIONS])
    with pytest.raises(BacktestDataError, match="calendar"):
        prepare_prices(_flat(), "ACWD")


def test_performance_known_answers():
    idx = pd.bdate_range("2020-01-01", periods=ANN)
    s = pd.Series(0.0004, index=idx) + pd.Series(np.tile([0.001, -0.001], ANN // 2), index=idx)
    rf = pd.Series(0.0, index=idx)
    p = performance(s, s, rf)
    assert p["CAGR %"] == pytest.approx(100 * ((1.0014 * 0.9994) ** (ANN / 2) - 1))
    assert p["vs bench pp"] == 0.0 and p["beta"] == pytest.approx(1.0)


def test_sharpe_and_sortino_are_measured_over_the_risk_free_rate():
    idx = pd.bdate_range("2020-01-01", periods=400)
    s = pd.Series(np.tile([0.02, 0.0, 0.01, -0.01], 100), index=idx)
    rf = pd.Series(0.001, index=idx)
    p = performance(s, s, rf)
    sd = np.std([0.02, 0.0, 0.01, -0.01] * 100, ddof=1)
    assert p["Sharpe"] == pytest.approx(0.004 / sd * np.sqrt(ANN))
    downside = np.sqrt((0.001 ** 2 + 0.011 ** 2) / 4)          # excess -0.001 and -0.011
    assert p["Sortino"] == pytest.approx(0.004 * np.sqrt(ANN) / downside)


def test_drawdown_tracking_error_and_ir_known_answers():
    idx = pd.bdate_range("2020-01-01", periods=ANN)
    b = pd.Series(0.0, index=idx)
    b.iloc[:3] = [0.10, -0.50, 1.50]        # a later, higher peak must not hide the -50%
    active = np.tile([0.002, 0.0], ANN // 2)
    p = performance(b + active, b, pd.Series(0.0, index=idx))
    assert performance(b, b, pd.Series(0.0, index=idx))["MaxDD %"] == pytest.approx(-50.0)
    sd = np.std(active, ddof=1)
    assert p["TE %"] == pytest.approx(100 * sd * np.sqrt(ANN))
    assert p["IR"] == pytest.approx(0.001 / sd * np.sqrt(ANN))


def test_rolling_share_counts_windows_the_strategy_wins():
    idx = pd.bdate_range("2015-01-01", periods=ANN * 5)
    b = pd.Series(np.random.default_rng(4).normal(0.0003, 0.01, len(idx)), index=idx)
    assert rolling_win_share(b + 1e-4, b) == 100.0
    assert rolling_win_share(b - 1e-4, b) == 0.0


def test_bootstrap_blocks_widen_the_doubt_on_a_regime_edge():
    # Active return in half-year regimes: blocks keep the regimes, i.i.d. draws do not.
    idx = pd.bdate_range("2015-01-01", periods=1260)
    regimes = np.tile(np.r_[np.full(126, 0.002), np.full(126, -0.0019)], 5)
    b = pd.Series(np.random.default_rng(2).normal(0.0003, 0.01, 1260), index=idx)
    rf = pd.Series(0.0, index=idx)
    blocks = block_bootstrap(b + regimes, b, rf, draws=500)[0]
    iid = block_bootstrap(b + regimes, b, rf, draws=500, block=1)[0]
    assert blocks > iid + 15


def test_bootstrap_sharpe_is_measured_over_the_risk_free_rate():
    # Twice the benchmark: same raw Sharpe, but a higher excess-return Sharpe when rf > 0.
    idx = pd.bdate_range("2020-01-01", periods=600)
    b = pd.Series(np.random.default_rng(5).normal(0.0006, 0.01, 600), index=idx)
    rf = pd.Series(0.0002, index=idx)
    assert block_bootstrap(2 * b, b, rf, draws=200)[1] == 0.0


def test_bootstrap_sees_a_sure_edge_and_a_sure_loss():
    idx = pd.bdate_range("2020-01-01", periods=600)
    b = pd.Series(np.random.default_rng(1).normal(0.0003, 0.01, 600), index=idx)
    rf = pd.Series(0.0, index=idx)
    assert block_bootstrap(b + 1e-4, b, rf, draws=200)[0] == 0.0
    assert block_bootstrap(b - 1e-4, b, rf, draws=200)[0] == 100.0
