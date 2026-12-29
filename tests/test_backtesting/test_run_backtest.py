"""The harness's entry point: spec validation and the pre-flight stop (record 0027)."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from scripts import run_backtest
from src.backtesting.engine import BacktestDataError
from src.backtesting.metrics import ANN
from src.backtesting.spec import BacktestSpecError, parse_spec
from src.portfolio.pipeline import RawPriceBasisError

SPEC = """
name = "t"
start = "2016-01-04"
split = "2017-01-02"
benchmark = "ACWD"
risk_free = "CASH"
offsets = [0, 5]
cost_sensitivity_bps = [10.0]
[funds.ACWD]
fmp = "ACWD.L"
isin = "X1"
[funds.X]
fmp = "X.L"
isin = "X2"
[funds.CASH]
fmp = "CASH"
isin = "X3"
[[arms]]
name = "all X"
weights = { X = 1.0 }
"""


def _raw(**arms) -> dict:
    import tomllib
    raw = tomllib.loads(SPEC)
    raw.update(arms)
    return raw


@pytest.mark.unit
def test_spec_rejects_unknown_funds_leverage_and_gaps():
    assert parse_spec(_raw()).arms[0].weights == {"X": 1.0}
    with pytest.raises(BacktestSpecError, match="unknown funds"):
        parse_spec(_raw(arms=[{"name": "a", "weights": {"Q": 1.0}}]))
    with pytest.raises(BacktestSpecError, match="no leverage"):
        parse_spec(_raw(arms=[{"name": "a", "weights": {"X": 0.8, "ACWD": 0.3}}]))
    with pytest.raises(BacktestSpecError, match="long-only"):
        parse_spec(_raw(arms=[{"name": "a", "weights": {"X": -0.2}}]))
    raw = _raw()
    del raw["benchmark"]
    with pytest.raises(BacktestSpecError, match="missing"):
        parse_spec(raw)


def _panel(tmp_path, stub: bool, edit=None):
    days = pd.bdate_range("2015-01-01", "2018-12-31")
    rng = np.random.default_rng(3)
    x = 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, len(days)))
    if stub:   # decays to under 2% of its peak: pre-flight G3 must flag it
        x = x * np.linspace(1.0, 0.005, len(days))
    panel = pd.DataFrame({
        "ACWD": 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, len(days))),
        "X": x, "CASH": np.linspace(100, 104, len(days))}, index=days)
    if edit is not None:
        edit(panel)
    path = tmp_path / "panel.parquet"
    panel.to_parquet(path)
    spec = tmp_path / "spec.toml"
    spec.write_text(SPEC, encoding="utf-8")
    return spec, path


def _run(monkeypatch, spec, panel, runs) -> int:
    monkeypatch.setattr(sys, "argv", ["run_backtest.py", str(spec), "--panel", str(panel),
                                      "--panel-basis", "synthetic", "--runs-root", str(runs)])
    return run_backtest.main()


@pytest.mark.integration
def test_failed_preflight_stops_the_run_before_any_result(tmp_path, monkeypatch):
    spec, panel = _panel(tmp_path, stub=True)
    assert _run(monkeypatch, spec, panel, tmp_path / "runs") == 1
    run_dir = next((tmp_path / "runs").iterdir())
    assert "PRE-FLIGHT FAILED" in (run_dir / "preflight.txt").read_text(encoding="utf-8")
    assert not (run_dir / "report.txt").exists()


@pytest.mark.integration
def test_clean_panel_writes_report_and_manifest(tmp_path, monkeypatch):
    spec, panel = _panel(tmp_path, stub=False)
    assert _run(monkeypatch, spec, panel, tmp_path / "runs") == 0
    run_dir = next((tmp_path / "runs").iterdir())
    for name in ("spec.toml", "preflight.txt", "report.txt", "results.csv",
                 "daily.parquet", "manifest.json"):
        assert (run_dir / name).exists(), name
    text = (run_dir / "report.txt").read_text(encoding="utf-8")
    assert text.startswith("=") and "PRE-FLIGHT PASSED" in text
    assert "declared, not verified: synthetic" in text and "4 bps one way" in text
    assert "PRE (2016-01-04 -> 2017-01-01)" in text and "POST (2017-01-02 -> 2018-12-31)" in text
    def cagr(block: str) -> float:                             # the 'all X' row's CAGR
        row = next(r for r in block.splitlines() if r.strip().startswith("all X"))
        return float(row.split()[2])
    full = text.split("FULL (")[1].split("PRE (")[0]
    post = text.split("POST (")[1].split("BOOTSTRAP")[0]
    sens = text.split("COST SENSITIVITY 10 bps")[1]
    assert cagr(sens) < cagr(full)                             # dearer trading, lower CAGR
    x = pd.read_parquet(run_dir / "daily.parquet")["all X"].loc["2017-01-02":]
    assert cagr(post) == pytest.approx(100 * ((1 + x).prod() ** (ANN / len(x)) - 1), abs=0.006)


@pytest.mark.integration
def test_a_session_still_trading_is_cut_from_the_panel(tmp_path):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    spec_file, panel_file = _panel(tmp_path, stub=False)
    # 2018-12-31 is the panel's last row; at 07:44 New York time it has not closed.
    during = datetime(2018, 12, 31, 7, 44, tzinfo=ZoneInfo("America/New_York"))
    panel = run_backtest.build_panel(run_backtest.load_spec(spec_file), tmp_path,
                                     panel_file, now=during)
    assert panel.index[-1] == pd.Timestamp("2018-12-28")
    after = datetime(2018, 12, 31, 19, 0, tzinfo=ZoneInfo("America/New_York"))
    panel = run_backtest.build_panel(run_backtest.load_spec(spec_file), tmp_path,
                                     panel_file, now=after)
    assert panel.index[-1] == pd.Timestamp("2018-12-31")


@pytest.mark.integration
def test_impossible_move_halts_on_the_live_basis_guard(tmp_path, monkeypatch):
    def jump(panel):
        panel.iloc[300:, 1] *= 1.6
    spec, panel = _panel(tmp_path, stub=False, edit=jump)
    with pytest.raises(RawPriceBasisError) as fired:
        _run(monkeypatch, spec, panel, tmp_path / "runs")
    assert "calendar-aligned" not in str(fired.value)          # the raw panel's own guard


@pytest.mark.integration
def test_a_jump_across_a_missing_print_still_halts(tmp_path, monkeypatch):
    def gap_then_jump(panel):
        panel.iloc[300, 1] = np.nan
        panel.iloc[301:, 1] *= 3.0
    spec, panel = _panel(tmp_path, stub=False, edit=gap_then_jump)
    with pytest.raises(RawPriceBasisError, match="calendar-aligned"):
        _run(monkeypatch, spec, panel, tmp_path / "runs")


@pytest.mark.integration
def test_risk_free_gap_halts_instead_of_reading_zero(tmp_path, monkeypatch):
    def gap(panel):
        panel.loc["2016-06-01":"2017-06-01", "CASH"] = np.nan
    spec, panel = _panel(tmp_path, stub=False, edit=gap)
    with pytest.raises(BacktestDataError, match="risk-free CASH"):
        _run(monkeypatch, spec, panel, tmp_path / "runs")


@pytest.mark.integration
def test_fmp_refresh_stays_inside_the_run_folder(tmp_path, monkeypatch):
    spec_file, panel_file = _panel(tmp_path, stub=False)
    seen = {}

    def fake_refresh(symbols, calendar_reference, cache_dir, processed_dir, **kw):
        seen.update(cache_dir=cache_dir, processed_dir=processed_dir)
        frame = pd.read_parquet(panel_file).rename(columns={"ACWD": "ACWD.L", "X": "X.L"})
        frame.to_parquet(processed_dir / run_backtest.PANEL_FILENAME)
        return type("S", (), {"failed": ()})()

    monkeypatch.setattr(run_backtest, "refresh_prices", fake_refresh)
    monkeypatch.setattr(sys, "argv", ["run_backtest.py", str(spec_file),
                                      "--runs-root", str(tmp_path / "runs")])
    assert run_backtest.main() == 0
    run_dir = next((tmp_path / "runs").iterdir())
    assert run_dir in seen["cache_dir"].parents and run_dir in seen["processed_dir"].parents
    assert "fetched by this run" in (run_dir / "report.txt").read_text(encoding="utf-8")

    monkeypatch.setattr(run_backtest, "refresh_prices",
                        lambda *a, **k: type("S", (), {"failed": ("X.L",)})())
    with pytest.raises(BacktestDataError, match="FMP returned nothing for X.L"):
        run_backtest.main()
