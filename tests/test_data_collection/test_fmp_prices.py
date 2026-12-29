"""Tests for the FMP dividend-adjusted price path.

The overlap check is the reason this module exists: a dividend-adjusted series is
rescaled backwards at every distribution, so appending to an old cache would
splice two adjustment bases — the 2026-09-12 defect in a new form.
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.data_collection import fmp_prices as fp
from src.utils.market_hours import ET

pytestmark = pytest.mark.unit

FRIDAY = pd.Timestamp("2026-09-11")
AFTER_FRIDAY_PUBLICATION = datetime(2026, 9, 12, 10, 0, tzinfo=ET)   # Saturday morning


def _frame(end: pd.Timestamp, periods: int, start_value: float = 100.0) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.bdate_range(end=end, periods=periods), name="date")
    values = start_value + np.arange(periods, dtype=float)
    return pd.DataFrame({"adj_close": values, "volume": 1_000.0}, index=idx)


def test_expected_session_waits_for_publication_and_skips_weekends():
    assert fp.expected_last_session(datetime(2026, 9, 14, 17, 0, tzinfo=ET)) == FRIDAY  # Mon, before 18:00
    assert fp.expected_last_session(datetime(2026, 9, 14, 19, 0, tzinfo=ET)) == pd.Timestamp("2026-09-14")
    assert fp.expected_last_session(datetime(2026, 9, 13, 12, 0, tzinfo=ET)) == FRIDAY  # Sunday


def test_current_cache_makes_no_request(tmp_path):
    fp._write_atomic(_frame(FRIDAY, 30), tmp_path / "SPY.parquet")
    calls = []
    result = fp.refresh_ticker("SPY", "k", tmp_path, FRIDAY,
                               fetch=lambda *a: calls.append(a))
    assert result.action == fp.ACTION_CURRENT
    assert calls == []


def test_unchanged_overlap_appends_only_new_bars(tmp_path):
    full = _frame(FRIDAY, 40)
    fp._write_atomic(full.iloc[:-2], tmp_path / "SPY.parquet")
    result = fp.refresh_ticker("SPY", "k", tmp_path, FRIDAY, fetch=lambda t, k, s: full.loc[s:])
    assert result.action == fp.ACTION_APPENDED
    assert pd.read_parquet(tmp_path / "SPY.parquet")["adj_close"].equals(full["adj_close"])


def test_rescaled_history_triggers_full_refetch(tmp_path):
    """A new distribution lowers every earlier adjusted close; the cache must not keep the old basis."""
    old_basis = _frame(FRIDAY - pd.Timedelta(days=3), 40)
    fp._write_atomic(old_basis, tmp_path / "SCHD.parquet")
    new_basis = _frame(FRIDAY, 41)
    new_basis["adj_close"] *= 0.99            # rescaled by a 1% distribution
    starts = []

    def fetch(ticker, key, start):
        starts.append(start)
        return new_basis.loc[start:]

    result = fp.refresh_ticker("SCHD", "k", tmp_path, FRIDAY, fetch=fetch)
    assert result.action == fp.ACTION_REFETCHED
    assert starts[-1] == fp.HISTORY_START
    assert pd.read_parquet(tmp_path / "SCHD.parquet")["adj_close"].equals(new_basis["adj_close"])


MONDAY = pd.Timestamp("2026-09-14")
MONDAY_INTRADAY = datetime(2026, 9, 14, 7, 44, tzinfo=ET)    # London open, Monday not closed


def test_an_unfinished_session_is_never_cached(tmp_path):
    """FMP serves Monday's intraday price as Monday's bar; only Friday is a close."""
    served = _frame(MONDAY, 41)                                # ends with the intraday bar
    fetch = lambda t, k, s: served.loc[s:]
    new = fp.refresh_ticker("IWMO.L", "k", tmp_path, FRIDAY, fetch=fetch)
    assert new.action == fp.ACTION_NEW
    assert pd.read_parquet(tmp_path / "IWMO.L.parquet").index.max() == FRIDAY

    fp._write_atomic(served.iloc[:-5], tmp_path / "IWQU.L.parquet")   # cache to the Monday before
    appended = fp.refresh_ticker("IWQU.L", "k", tmp_path, FRIDAY, fetch=fetch)
    assert appended.action == fp.ACTION_APPENDED
    assert pd.read_parquet(tmp_path / "IWQU.L.parquet").index.max() == FRIDAY


def test_a_cached_unfinished_session_is_refetched(tmp_path):
    fp._write_atomic(_frame(MONDAY, 41), tmp_path / "ACWD.L.parquet")  # written before the rule
    starts = []

    def fetch(ticker, key, start):
        starts.append(start)
        return _frame(MONDAY, 41).loc[start:]

    result = fp.refresh_ticker("ACWD.L", "k", tmp_path, FRIDAY, fetch=fetch)
    assert result.action == fp.ACTION_REFETCHED and starts == [fp.HISTORY_START]
    assert pd.read_parquet(tmp_path / "ACWD.L.parquet").index.max() == FRIDAY


def test_a_rescale_refetch_is_cut_at_the_last_close_too(tmp_path):
    fp._write_atomic(_frame(FRIDAY - pd.Timedelta(days=3), 40), tmp_path / "SCHD.parquet")
    served = _frame(MONDAY, 42)
    served["adj_close"] *= 0.99                                 # a distribution rescaled history
    result = fp.refresh_ticker("SCHD", "k", tmp_path, FRIDAY, fetch=lambda t, k, s: served.loc[s:])
    assert result.action == fp.ACTION_REFETCHED
    assert pd.read_parquet(tmp_path / "SCHD.parquet").index.max() == FRIDAY


def test_a_panel_holding_an_unfinished_session_is_not_loadable(tmp_path):
    """If the self-heal refetch fails, the panel still holds the partial bar: refuse it."""
    panel = _frame(MONDAY, 30).rename(columns={"adj_close": "ACWD.L"})[["ACWD.L"]]
    fp._write_atomic(panel, tmp_path / fp.PANEL_FILENAME)
    (tmp_path / fp.STATE_FILENAME).write_text(json.dumps({"symbols": ["ACWD.L"]}))
    status = fp.price_data_status(["ACWD.L"], tmp_path, now=MONDAY_INTRADAY)
    assert not status.is_current and "unfinished session" in status.reason


def test_refresh_during_the_session_builds_a_panel_of_closes_only(tmp_path):
    cache, processed = tmp_path / "cache", tmp_path / "processed"
    data = {"ACWD.L": _frame(MONDAY, 60, 300.0), "IWMO.L": _frame(MONDAY, 60, 100.0)}
    summary = fp.refresh_prices(["IWMO.L"], "ACWD.L", api_key="k", cache_dir=cache,
                                processed_dir=processed, now=MONDAY_INTRADAY,
                                fetch=lambda t, k, s: data[t].loc[s:])
    assert summary.panel_end == FRIDAY
    status = fp.price_data_status(["IWMO.L"], processed, now=MONDAY_INTRADAY)
    assert status.is_current and str(FRIDAY.date()) in status.reason


def test_refresh_builds_panel_and_record(tmp_path):
    cache, processed = tmp_path / "cache", tmp_path / "processed"
    data = {"ACWD.L": _frame(FRIDAY, 60, 300.0), "IWMO.L": _frame(FRIDAY, 60, 100.0)}
    summary = fp.refresh_prices(["IWMO.L"], "ACWD.L", api_key="k", cache_dir=cache,
                                processed_dir=processed, now=AFTER_FRIDAY_PUBLICATION,
                                fetch=lambda t, k, s: data[t].loc[s:])
    panel = pd.read_parquet(processed / fp.PANEL_FILENAME)
    assert list(panel.columns) == ["ACWD.L", "IWMO.L"]
    assert summary.panel_end == FRIDAY and summary.counts == {fp.ACTION_NEW: 2}
    assert json.loads((processed / fp.STATE_FILENAME).read_text())["symbols"] == ["ACWD.L", "IWMO.L"]
    assert fp.price_data_status(["IWMO.L"], processed, now=AFTER_FRIDAY_PUBLICATION).is_current
    missing = fp.price_data_status(["IWMO.L", "IWQU.L"], processed, now=AFTER_FRIDAY_PUBLICATION)
    assert not missing.is_current and "IWQU.L" in missing.reason


def test_refresh_refuses_without_calendar_reference(tmp_path):
    with pytest.raises(fp.FmpPriceError, match="market calendar"):
        fp.refresh_prices(["IWMO.L"], "ACWD.L", api_key="k", cache_dir=tmp_path / "c",
                          processed_dir=tmp_path / "p", now=AFTER_FRIDAY_PUBLICATION,
                          fetch=lambda t, k, s: None)


def test_stale_panel_forces_refresh_but_a_holiday_does_not_loop(tmp_path):
    fp._write_atomic(_frame(FRIDAY, 30).rename(columns={"adj_close": "ACWD.L"})[["ACWD.L"]],
                     tmp_path / fp.PANEL_FILENAME)
    tuesday_night = datetime(2026, 9, 15, 20, 0, tzinfo=ET)      # expects Tue 09-15
    record = {"symbols": ["ACWD.L"], "n_tickers": 1,
              "refreshed_at": datetime(2026, 9, 14, 9, 0, tzinfo=ET).isoformat()}
    (tmp_path / fp.STATE_FILENAME).write_text(json.dumps(record))
    assert not fp.price_data_status(["ACWD.L"], tmp_path, now=tuesday_night).is_current

    # A refresh after Tuesday's publication that still ends Friday: FMP has nothing newer.
    record["refreshed_at"] = datetime(2026, 9, 15, 19, 30, tzinfo=ET).isoformat()
    (tmp_path / fp.STATE_FILENAME).write_text(json.dumps(record))
    assert fp.price_data_status(["ACWD.L"], tmp_path, now=tuesday_night).is_current


def test_panel_not_built_by_a_refresh_is_not_current(tmp_path):
    fp._write_atomic(_frame(FRIDAY, 30)[["adj_close"]], tmp_path / fp.PANEL_FILENAME)
    status = fp.price_data_status(["ACWD.L"], tmp_path, now=AFTER_FRIDAY_PUBLICATION)
    assert not status.is_current and "not built by an FMP refresh" in status.reason
