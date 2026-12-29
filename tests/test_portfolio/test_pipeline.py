"""Tests for the strategy's price load and its three halting guards.

Each guard is driven from the real entry point, ``collect_prices``, so a pass
proves it fires on the path the applet uses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_collection.fmp_prices import PANEL_FILENAME
from src.portfolio.pipeline import (
    MissingFundError,
    RawPriceBasisError,
    StalePriceDataError,
    collect_prices,
)
from tests.test_portfolio.policy_factory import make_policy

pytestmark = pytest.mark.unit

POLICY = make_policy(tickers=("IWMO", "IWQU"))
SYMBOLS = ["IWMO.L", "IWQU.L", "BMK.L"]


def _panel(end: pd.Timestamp | None = None, periods: int = 300) -> pd.DataFrame:
    end = end if end is not None else pd.Timestamp.today().normalize()
    idx = pd.bdate_range(end=end, periods=periods)
    rng = np.random.default_rng(0)
    data = {s: 100 * np.cumprod(1 + rng.normal(0, 0.01, periods)) for s in SYMBOLS}
    data["OTHER.L"] = np.linspace(10, 20, periods)
    return pd.DataFrame(data, index=idx)


def _save(tmp_path, panel: pd.DataFrame):
    panel.to_parquet(tmp_path / PANEL_FILENAME)
    return tmp_path


def test_loads_only_the_policy_funds_renamed_to_ib_tickers(tmp_path):
    load = collect_prices(POLICY, _save(tmp_path, _panel()))
    assert list(load.prices.columns) == ["IWMO", "IWQU", "BMK"]
    assert load.n_tickers == 3 and not load.prices.isna().any().any()


def test_no_panel_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect_prices(POLICY, tmp_path)


def test_missing_fund_halts(tmp_path):
    with pytest.raises(MissingFundError, match="IWQU.L"):
        collect_prices(POLICY, _save(tmp_path, _panel().drop(columns="IWQU.L")))


def test_unadjusted_split_halts(tmp_path):
    panel = _panel()
    panel.iloc[-50:, panel.columns.get_loc("IWMO.L")] /= 4      # a 4:1 split never adjusted
    with pytest.raises(RawPriceBasisError, match="IWMO"):
        collect_prices(POLICY, _save(tmp_path, panel))


def test_a_move_in_a_fund_outside_the_policy_is_ignored(tmp_path):
    panel = _panel()
    panel.iloc[-50:, panel.columns.get_loc("OTHER.L")] /= 4
    assert collect_prices(POLICY, _save(tmp_path, panel)).n_tickers == 3


def test_stale_panel_halts(tmp_path):
    # The panel runs on business days, so roll back to one: otherwise a weekend
    # end date makes the last print, and the lag, depend on the day the test runs.
    old_end = pd.offsets.BDay().rollback(pd.Timestamp.today().normalize() - pd.Timedelta(days=16))
    lag = (pd.Timestamp.today().normalize() - old_end).days
    with pytest.raises(StalePriceDataError, match=f"{lag}d"):
        collect_prices(POLICY, _save(tmp_path, _panel(end=old_end)))


def test_one_fund_stopped_printing_halts_even_in_a_fresh_panel(tmp_path):
    panel = _panel()
    panel.iloc[-10:, panel.columns.get_loc("IWQU.L")] = np.nan
    with pytest.raises(StalePriceDataError, match="IWQU"):
        collect_prices(POLICY, _save(tmp_path, panel))


def test_long_weekend_lag_is_tolerated(tmp_path):
    end = pd.Timestamp.today().normalize() - pd.Timedelta(days=4)
    assert collect_prices(POLICY, _save(tmp_path, _panel(end=end))).n_tickers == 3
