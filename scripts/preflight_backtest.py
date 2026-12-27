"""Pre-flight gates that a backtest must pass before its results are reported.

Each gate corresponds to a failure that reached the operator on 2026-09-12
without anyone noticing at the point of reporting (see the project CLAUDE.md,
"Pre-flight — the six gates"). Exit code is non-zero if any gate fails. Print
the full report into the result you are about to quote.

Usage
-----
    python scripts/preflight_backtest.py --prices PANEL.parquet --benchmark ACWD.L
                                         (--scores CACHE.parquet | --fixed-weights)
                                         [--exclusions FILE]

``--fixed-weights`` declares that the strategy under test scores nothing (the
live strategy holds fixed weights), so G1 and G4 do not apply. Without it a
missing ``--scores`` fails the run, so a factor backtest cannot skip G1 by
omission.

Gates
-----
  G1  factor coverage      every factor scores >= MIN_COVERAGE of the universe at
                           >= MIN_DATE_FRACTION of rebalance dates
                           (needs --scores; not applicable with --fixed-weights)
  G2  data basis           cross-sectional shock days listed for explanation;
                           benchmark present in the same panel
  G3  universe hygiene     no dead / frozen / stub / noise series, no leveraged
                           or inverse funds from the known-ticker list
  G4  cache freshness      the scores cache's rebalance dates match what the panel
                           implies (needs --scores; not applicable with --fixed-weights)

G5 (reproduction) and G6 (provenance) are procedural. They are not automated
here, and a PASS below does not cover them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TD = 252

# G1
MIN_COVERAGE = 0.50
MIN_DATE_FRACTION = 0.90
# G2
SHOCK_MEDIAN_ABS_RET = 0.04
# G3
NOISE_MAX_DAYS = 5          # |ret| > 25% days a real broad/sector fund can have
STUB_FRACTION = 0.02        # last close < 2% of max
FROZEN_UNIQUE_60D = 2
# Leveraged / inverse US funds known to have reached earlier panels (2026-09-12).
KNOWN_LEVERAGED = {"UBR", "ROM", "QLD", "UWM", "UGL", "UBT", "UST", "SSO", "DDM", "MVV",
                   "UPRO", "TQQQ", "SPXL", "TECL", "SOXL", "TNA", "NAIL", "LABU", "DUSL",
                   "GBTC"}   # GBTC is not leveraged but is crypto, outside the mandate


def _rebalance_dates(prices: pd.DataFrame, freq: str, warmup_days: int) -> pd.DatetimeIndex:
    """Month-end rebalance dates the panel implies, snapped to trading days.

    Must match the schedule the scores cache was built on, so G4 can tell a
    stale cache from a fresh one.

    Args:
        prices: wide close panel, dates as index.
        freq: pandas offset alias for the schedule ("ME" = month end).
        warmup_days: trading days of history required before the first date.

    Returns:
        Unique rebalance dates, each the last trading day on or before the
        scheduled date.
    """
    first_scorable = prices.index[0] + pd.Timedelta(days=int(warmup_days * 1.5))
    schedule = pd.date_range(first_scorable, prices.index[-1], freq=freq)
    return pd.DatetimeIndex(
        [prices.index[prices.index.searchsorted(d, side="left") - 1]
         for d in schedule if d > prices.index[0]]
    ).unique()


def _load_scores(path: Path) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Read a tidy scores cache (index date, ticker, factor) and its rebalance dates."""
    raw = pd.read_parquet(path)
    dates = pd.DatetimeIndex(sorted(raw.index.get_level_values("date").unique()))
    return raw, dates


def gate_factor_coverage(raw: pd.DataFrame) -> tuple[bool, str]:
    s = raw["score"] if "score" in raw.columns else raw.iloc[:, 0]
    w = s.unstack("factor")
    lines, ok = [], True
    for f in w.columns:
        cov = w[f].groupby(level="date").apply(lambda x: x.notna().mean())
        frac_ok = float((cov >= MIN_COVERAGE).mean())
        first_ok = cov[cov >= MIN_COVERAGE].index.min()
        passed = frac_ok >= MIN_DATE_FRACTION
        ok &= passed
        lines.append(f"    {f:11s} covered>={MIN_COVERAGE:.0%} at {frac_ok:6.1%} of "
                     f"{len(cov)} dates  (first ok: {first_ok.date() if pd.notna(first_ok) else 'never'})"
                     f"  {'PASS' if passed else 'FAIL'}")
    return ok, "\n".join(lines)


def gate_data_basis(px: pd.DataFrame, benchmark: str) -> tuple[bool, str]:
    lines, ok = [], True
    if benchmark not in px.columns:
        ok = False
        lines.append(f"    benchmark {benchmark} NOT in panel  FAIL")
    else:
        lines.append(f"    benchmark {benchmark} in panel  PASS")
    rets = px.pct_change()
    med = rets.abs().median(axis=1)
    shocks = med[med > SHOCK_MEDIAN_ABS_RET]
    lines.append(f"    cross-sectional shock days (median |ret| > {SHOCK_MEDIAN_ABS_RET:.0%}): "
                 f"{len(shocks)} — EACH MUST BE EXPLAINED in the result")
    for d, v in shocks.items():
        bm = rets.loc[d, benchmark] if benchmark in px.columns else np.nan
        lines.append(f"      {d.date()}  median |ret| {v:6.2%}   {benchmark} {bm:+7.2%}   "
                     f"tickers moving: {int(rets.loc[d].notna().sum())}")
    return ok, "\n".join(lines)


def gate_universe_hygiene(px: pd.DataFrame, exclusions: set[str]) -> tuple[bool, str]:
    lines, bad = [], {}
    rets = px.pct_change()
    noise = (rets.abs() > 0.25).sum()
    last = px.ffill().iloc[-1]
    mx = px.max()
    frozen = px.apply(lambda s: s.dropna().tail(60).nunique() <= FROZEN_UNIQUE_60D)
    stub = last < STUB_FRACTION * mx
    for t in px.columns:
        reasons = []
        if noise[t] > NOISE_MAX_DAYS:
            reasons.append(f"noise({int(noise[t])}d>25%)")
        if bool(frozen[t]):
            reasons.append("frozen")
        if bool(stub[t]):
            reasons.append(f"stub({last[t]:.4g}/{mx[t]:.4g})")
        if t in KNOWN_LEVERAGED:
            reasons.append("leveraged/out-of-mandate")
        if reasons and t not in exclusions:
            bad[t] = ", ".join(reasons)
    lines.append(f"    {len(px.columns)} tickers, {len(exclusions)} pre-excluded, "
                 f"{len(bad)} FLAGGED and not excluded  {'PASS' if not bad else 'FAIL'}")
    for t, r in sorted(bad.items()):
        lines.append(f"      {t:6s} {r}")
    return not bad, "\n".join(lines)


def gate_cache_freshness(cached_dates: pd.DatetimeIndex, px: pd.DataFrame) -> tuple[bool, str]:
    cached = pd.DatetimeIndex(sorted(cached_dates))
    expected = _rebalance_dates(px, "ME", 252)
    same = len(cached) == len(expected) and cached.equals(pd.DatetimeIndex(expected))
    msg = (f"    cache has {len(cached)} rebalance dates {cached.min().date()}->{cached.max().date()}; "
           f"panel implies {len(expected)} {expected.min().date()}->{expected.max().date()}  "
           f"{'PASS' if same else 'FAIL (stale cache — delete and recompute)'}")
    return same, msg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prices", required=True, type=Path)
    ap.add_argument("--scores", type=Path, default=None)
    ap.add_argument("--benchmark", required=True,
                    help="benchmark column in the same panel, e.g. ACWD.L")
    ap.add_argument("--fixed-weights", action="store_true",
                    help="the strategy scores nothing; G1 and G4 do not apply")
    ap.add_argument("--exclusions", type=Path, default=None,
                    help="one ticker per line; already removed from the run under test")
    args = ap.parse_args()

    px = pd.read_parquet(args.prices).sort_index()
    px.index = pd.to_datetime(px.index)
    excl = set(args.exclusions.read_text().split()) if args.exclusions else set()
    px_run = px.drop(columns=[c for c in excl if c in px.columns])

    print("=" * 88)
    print(f"PRE-FLIGHT  panel={args.prices.name}  {px_run.shape[1]} tickers  "
          f"{px_run.index.min().date()} -> {px_run.index.max().date()}")
    print("=" * 88)

    results = []
    ok2, m2 = gate_data_basis(px_run, args.benchmark)
    print(f"G2 data basis:\n{m2}")
    results.append(ok2)

    ok3, m3 = gate_universe_hygiene(px_run, excl)
    print(f"G3 universe hygiene:\n{m3}")
    results.append(ok3)

    if args.scores is not None:
        raw, cached_dates = _load_scores(args.scores)
        ok1, m1 = gate_factor_coverage(raw)
        print(f"G1 factor coverage:\n{m1}")
        results.append(ok1)
        ok4, m4 = gate_cache_freshness(cached_dates, px_run)
        print(f"G4 cache freshness:\n{m4}")
        results.append(ok4)
    elif args.fixed_weights:
        print("G1/G4 not applicable: --fixed-weights (the strategy scores nothing)")
    else:
        print("G1/G4 skipped (no --scores and no --fixed-weights) — NOT a pass")

    verdict = all(results) and (args.scores is not None or args.fixed_weights)
    print("=" * 88)
    print(f"PRE-FLIGHT {'PASSED' if verdict else 'FAILED'}  — "
          f"{'results may be reported, with the shock days explained' if verdict else 'DO NOT REPORT'}")
    print("=" * 88)
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
