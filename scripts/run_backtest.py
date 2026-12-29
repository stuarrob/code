"""Run a backtest spec through pre-flight and the harness (record 0027).

Usage
-----
    python scripts/run_backtest.py SPEC.toml [--panel PANEL.parquet --panel-basis TEXT]
                                             [--cost-bps X]

Without ``--panel`` the spec's funds are fetched from FMP (dividend-adjusted)
into the run folder, cache and panel both; the live app's cache and panel are
never touched. ``--panel`` reuses an existing panel whose columns are the spec's
fund names or FMP symbols (for reproducing an archived result); its basis must
be declared with ``--panel-basis`` and is reported as declared, not verified.
Either way the live loader's basis guard (no one-day move over 50%) runs on the
panel and halts the run if it fires. ``--cost-bps`` overrides the project cost
model and is recorded in the manifest; use it only to reproduce a result run at
another cost.

Steps: build the panel -> run ``preflight_backtest.py --fixed-weights`` and stop
if it fails -> run every arm, staggered -> write to
``~/trade_data/ETFTrader/research/runs/<date>_<time>_<name>/``:
spec.toml, panel.parquet, preflight.txt, report.txt (which opens with the
pre-flight report), results.csv, daily.parquet, manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.backtesting.costs import TransactionCostModel  # noqa: E402
from src.backtesting.engine import (  # noqa: E402
    BacktestDataError,
    prepare_prices,
    risk_free_returns,
    run_staggered,
)
from src.backtesting.metrics import block_bootstrap, performance, rolling_win_share  # noqa: E402
from src.backtesting.spec import BacktestSpec, load_spec  # noqa: E402
from src.backtesting.strategies import fixed_weights  # noqa: E402
from src.data_collection.fmp_prices import (  # noqa: E402
    DATA_ROOT,
    PANEL_FILENAME,
    expected_last_session,
    refresh_prices,
)
from src.portfolio.pipeline import _assert_total_return_basis  # noqa: E402

RUNS_ROOT = DATA_ROOT / "research" / "runs"
PREFLIGHT = REPO / "scripts" / "preflight_backtest.py"
FMP_BASIS = "FMP dividend-adjusted (total-return) closes, fetched by this run"


def project_cost_bps() -> float:
    """One-way cost from the project cost model, in basis points of value traded.

    Raises:
        BacktestDataError: if the model has a fixed commission or minimum,
            which a weight-space backtest cannot represent.
    """
    model = TransactionCostModel()
    if model.commission or model.min_trade_cost:
        raise BacktestDataError("the cost model has fixed charges; the harness models bps only")
    return model.spread_bps + model.slippage_bps


def build_panel(spec: BacktestSpec, run_dir: Path, panel_path: Path | None,
                now: datetime | None = None) -> pd.DataFrame:
    """Fund-name columns, total-return closes; raises if any spec fund is missing.

    Rows after the last completed session (``expected_last_session(now)``) are
    dropped: FMP serves the current session's price while the market is open,
    and that is not a close. Dropped rows are printed with the run output.
    """
    if panel_path is None:
        fmp_dir = run_dir / "fmp"
        fmp_dir.mkdir()
        summary = refresh_prices([f.fmp for f in spec.funds.values()],
                                 calendar_reference=spec.funds[spec.benchmark].fmp,
                                 cache_dir=fmp_dir / "cache", processed_dir=fmp_dir)
        if summary.failed:
            raise BacktestDataError(f"FMP returned nothing for {', '.join(summary.failed)}")
        panel_path = fmp_dir / PANEL_FILENAME
    raw = pd.read_parquet(panel_path)
    raw.index = pd.to_datetime(raw.index)
    cols = {}
    for f in spec.funds.values():
        src = f.name if f.name in raw.columns else f.fmp if f.fmp in raw.columns else None
        if src is None:
            raise BacktestDataError(f"{f.name} ({f.fmp}) is not in {panel_path}")
        cols[f.name] = raw[src]
    panel = pd.DataFrame(cols).sort_index()
    cutoff = expected_last_session(now)
    late = panel.index[panel.index > cutoff]
    if len(late):
        print(f"Dropped {len(late)} row(s) after the last completed session {cutoff.date()}: "
              f"{', '.join(str(d.date()) for d in late)}")
        panel = panel.loc[:cutoff]
    _assert_total_return_basis(panel, source=str(panel_path))
    return panel


def run_preflight(panel_file: Path, benchmark: str, out: Path) -> bool:
    """Run the pre-flight script, save its report, return whether it passed."""
    proc = subprocess.run(
        [sys.executable, str(PREFLIGHT), "--prices", str(panel_file),
         "--benchmark", benchmark, "--fixed-weights"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    out.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    print(proc.stdout + proc.stderr)
    return proc.returncode == 0


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def _pair(p: tuple[float, float]) -> str:
    return f"{p[0]:5.1f} / {p[1]:5.1f}"


def evaluate(spec: BacktestSpec, prices: pd.DataFrame, cost_bps: float) -> dict[str, pd.Series]:
    """Daily net returns of every arm, staggered."""
    return {arm.name: run_staggered(fixed_weights(arm.weights), prices, spec.start, cost_bps,
                                    spec.risk_free, spec.offsets)
            for arm in spec.arms}


def report(spec: BacktestSpec, prices: pd.DataFrame, cost_bps: float,
           basis: str) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Text report, results table and daily returns for the headline cost."""
    rf = risk_free_returns(prices, spec.risk_free, spec.start)
    null_arms = {"benchmark": spec.benchmark, "comparator": spec.comparator}
    refs = {k: run_staggered(fixed_weights({v: 1.0}), prices, spec.start, cost_bps,
                             spec.risk_free, spec.offsets)
            for k, v in null_arms.items() if v}
    series = {f"{spec.benchmark} (benchmark)": refs["benchmark"]}
    if "comparator" in refs:
        series[f"{spec.comparator} (comparator)"] = refs["comparator"]
    series |= evaluate(spec, prices, cost_bps)
    bench = refs["benchmark"]
    end = bench.index[-1]
    lines = [f"{spec.name}: {bench.index[0].date()} -> {end.date()} | {basis} | "
             f"{cost_bps:g} bps one way | offsets {list(spec.offsets)} | rf {spec.risk_free}"]
    tables = []
    windows = [("FULL", spec.start, None),
               ("PRE", spec.start, spec.split - pd.Timedelta(days=1)),
               ("POST", spec.split, None)]
    for label, lo, hi in windows:
        table = pd.DataFrame({n: performance(s.loc[lo:hi], bench.loc[lo:hi], rf)
                              for n, s in series.items()}).T
        if "comparator" in refs:
            comp = refs["comparator"]
            table["vs comp pp"] = [performance(s.loc[lo:hi], comp.loc[lo:hi], rf)["vs bench pp"]
                                   for s in series.values()]
        lines.append(f"\n{label} ({(lo.date())} -> {(hi or end).date()})\n"
                     + table.round(2).to_string())
        table.insert(0, "window", label)
        tables.append(table)
    lines.append("\nBOOTSTRAP, full window (circular blocks): P(active <= 0) %, "
                 "P(Sharpe diff <= 0) %")
    for name, s in series.items():
        if s is bench:
            continue
        cells = [f"vs {spec.benchmark} {_pair(block_bootstrap(s, bench, rf))}"]
        if "comparator" in refs and s is not refs["comparator"]:
            cells.append(f"vs {spec.comparator} "
                         f"{_pair(block_bootstrap(s, refs['comparator'], rf))}")
        lines.append(f"  {name:32s} " + "   ".join(cells))
    lines.append(f"\nRolling 3y windows beating {spec.benchmark} (%):")
    for name, s in series.items():
        if s is not bench:
            lines.append(f"  {name:32s} {rolling_win_share(s, bench):.0f}")
    return "\n".join(lines), pd.concat(tables), pd.DataFrame(series)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", type=Path)
    ap.add_argument("--panel", type=Path, default=None)
    ap.add_argument("--panel-basis", default=None,
                    help="required with --panel: the basis of that panel, as you know it")
    ap.add_argument("--cost-bps", type=float, default=None)
    ap.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):   # Windows console: the reports hold non-ASCII
        sys.stdout.reconfigure(encoding="utf-8")

    if (args.panel is None) != (args.panel_basis is None):
        ap.error("--panel and --panel-basis go together")
    basis = FMP_BASIS if args.panel is None else f"declared, not verified: {args.panel_basis}"
    spec = load_spec(args.spec)
    cost_bps = args.cost_bps if args.cost_bps is not None else project_cost_bps()
    run_dir = args.runs_root / f"{datetime.now():%Y-%m-%d_%H%M%S}_{spec.name}"
    run_dir.mkdir(parents=True)
    shutil.copy(args.spec, run_dir / "spec.toml")

    panel = build_panel(spec, run_dir, args.panel)
    panel_file = run_dir / "panel.parquet"
    panel.to_parquet(panel_file)
    if not run_preflight(panel_file, spec.benchmark, run_dir / "preflight.txt"):
        print(f"PRE-FLIGHT FAILED: no results computed. See {run_dir / 'preflight.txt'}")
        return 1

    prices = prepare_prices(panel, spec.benchmark)
    # Again after the gap fill: a jump across a missing print is one move here.
    _assert_total_return_basis(prices, source=f"{panel_file} (calendar-aligned)")
    text, table, daily = report(spec, prices, cost_bps, basis)
    text = (run_dir / "preflight.txt").read_text(encoding="utf-8") + "\n" + text
    rf = risk_free_returns(prices, spec.risk_free, spec.start)
    for alt in spec.cost_sensitivity_bps:
        bench = run_staggered(fixed_weights({spec.benchmark: 1.0}), prices, spec.start, alt,
                              spec.risk_free, spec.offsets)
        text += f"\n\nCOST SENSITIVITY {alt:g} bps, full window: CAGR %, vs {spec.benchmark} pp"
        for name, s in evaluate(spec, prices, alt).items():
            p = performance(s, bench, rf)
            text += f"\n  {name:32s} {p['CAGR %']:6.2f}  {p['vs bench pp']:+6.2f}"
    print(text)
    (run_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    table.to_csv(run_dir / "results.csv")
    daily.to_parquet(run_dir / "daily.parquet")
    manifest = {
        "spec": spec.name, "run_dir": str(run_dir), "created": datetime.now().isoformat(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "panel_sha256": hashlib.sha256(panel_file.read_bytes()).hexdigest(),
        "panel_source": str(args.panel) if args.panel else "FMP refresh",
        "basis": basis, "cost_bps": cost_bps,
        "cost_source": "--cost-bps override" if args.cost_bps is not None else "project cost model",
        "funds": {f.name: {"fmp": f.fmp, "isin": f.isin} for f in spec.funds.values()},
        "python": platform.python_version(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nRun written to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
