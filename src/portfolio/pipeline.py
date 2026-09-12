"""ETF smart-beta pipeline — shared entry points for the applet + notebooks.

The three functions here are the *only* interface the applet and any
notebook should call to drive the ETF smart-beta flow. They wrap the
underlying `src.factors`, `src.data_collection.etf_filters`, and
`src.portfolio.optimizer` machinery so business logic never lives in a
notebook cell or a Streamlit page.

Per ADR-0001:
- The deterministic pipeline decides all numbers (universe, scores,
  weights). The applet and LLM narrator only display the results.
- Every tuneable parameter is read from :class:`SmartBetaPolicy` — no
  magic constants inside this module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.data_collection.etf_filters import filter_leveraged_etfs, filter_universe
from src.data_collection.series_hygiene import drop_unhealthy_series
from src.factors import (
    FactorIntegrator,
    MomentumFactor,
    QualityFactor,
    SimplifiedValueFactor,
    VolatilityFactor,
)
from src.portfolio.optimizer import (
    MeanVarianceOptimizer,
    MinVarianceOptimizer,
    RankBasedOptimizer,
    SimpleOptimizer,
)
from src.portfolio.policy import SmartBetaPolicy

logger = logging.getLogger(__name__)

DEFAULT_IB_CACHE_DIR = Path.home() / "trade_data" / "ETFTrader" / "ib_historical"
DEFAULT_PROCESSED_DIR = Path.home() / "trade_data" / "ETFTrader" / "processed"
REFRESH_IB_CLIENT_ID = 31  # Distinct from ib_state's read-only client (30).

ProgressCallback = Callable[[int, int, str], None]


@dataclass(frozen=True)
class RefreshResult:
    """Outcome of :func:`refresh_prices_from_ib`.

    Attributes:
        n_current: Tickers already up-to-date (no IB request made).
        n_stale: Tickers that were incrementally updated.
        n_missing: Tickers that were freshly downloaded.
        n_universe: Total tickers in the ETF universe.
        parquet_path: Path where the combined price matrix was saved.
    """

    n_current: int
    n_stale: int
    n_missing: int
    n_universe: int
    parquet_path: Path

_MIN_HISTORY_DAYS = 252
_MAX_MISSING_PCT = 10.0
# Freshness gate on the price panel. Deliberately fatal: if the data is not
# there, the strategy must not run. 7 calendar days tolerates a long weekend
# plus a missed refresh; beyond that the feed has actually stopped.
_MAX_STALENESS_DAYS = 7
# Share of tickers allowed to have no recent print while the panel as a whole
# looks fresh. Catches the case where the file keeps growing but individual
# funds silently stop updating (SPLG was 10 months behind inside a fresh file).
_MAX_STALE_TICKER_PCT = 5.0
_PROCESSED_FILENAMES = (
    "etf_prices_adjusted.parquet",
    "etf_prices_db.parquet",
    "etf_prices_ib.parquet",
    "etf_prices_filtered.parquet",
)

# The only panel on a total-return basis. Preferred outright when present and
# fresh, rather than left to win a freshness tie-break, because the basis
# matters more than a day of recency: the other three are raw closes, and the
# factors are specified on total return.
_ADJUSTED_FILENAME = "etf_prices_adjusted.parquet"

# Basis assertion. A real ETF's worst honest session is about -20% (March
# 2020), so an ordinary fund past this is an unadjusted split. Checked on load
# because assuming the basis is how VGT came to sit at -87% in the live matrix
# for five months. Crypto, commodity and leveraged products genuinely move this
# far, so the check tolerates a small tail and fails only on a broad breach.
_IMPOSSIBLE_DAILY_MOVE = 0.50
_MAX_IMPOSSIBLE_PCT = 3.0


# ────────────────────────────────────────────────────────────────
# Return types
# ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PriceLoad:
    """Outcome of :func:`collect_prices`.

    Attributes:
        prices: Wide DataFrame — dates × tickers, forward-filled.
        source: Human-readable label of the parquet file that was loaded.
        start_date: First price date in the frame.
        end_date: Last price date in the frame.
        n_tickers: Number of tickers surviving the quality filter.
        excluded_stale: Tickers dropped because they had no print inside
            the freshness window, with the reason for each. These survived
            the quality filter (so they have plenty of history) but have
            stopped printing recently — a forward-filled flat line, which
            depresses measured volatility and would *promote* the fund on
            the low-volatility factor if it were left in.
    """

    prices: pd.DataFrame
    source: str
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    n_tickers: int
    excluded_stale: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoringResult:
    """Outcome of :func:`score_factors`.

    Attributes:
        combined_scores: Integrated factor score per ticker (0-1 rank).
        factor_scores: Per-ticker per-factor DataFrame.
        active_weights: Weights actually used after any value-factor
            skip; sums to 1.0.
        universe: Tickers surviving the leveraged/quality filters.
        excluded_unhealthy: Tickers dropped by the price-series hygiene
            screen, with the reason for each (stub / frozen / noise).
    """

    combined_scores: pd.Series
    factor_scores: pd.DataFrame
    active_weights: dict[str, float]
    universe: tuple[str, ...]
    excluded_unhealthy: dict[str, str] = field(default_factory=dict)


# ────────────────────────────────────────────────────────────────
# 1. Collect
# ────────────────────────────────────────────────────────────────

def collect_prices(
    policy: SmartBetaPolicy,
    processed_dir: Path,
    max_history_years: float = 5.0,
    max_staleness_days: int = _MAX_STALENESS_DAYS,
    max_stale_ticker_pct: float = _MAX_STALE_TICKER_PCT,
) -> PriceLoad:
    """Load the most recent cached ETF price matrix and apply the quality filter.

    Priority order (matches s2_collect.py): Databento → IB → yfinance.

    Args:
        policy: The active policy (used for the min-history requirement
            via ``factor_lookbacks.momentum``).
        processed_dir: Directory containing the ``etf_prices_*.parquet``
            files (typically ``~/trade_data/ETFTrader/processed``).
        max_history_years: Trim history to this many trailing years so
            factor scoring never sees data older than we care about.
        max_staleness_days: Calendar days the newest bar may lag today before
            loading is refused. Pass a large number ONLY for research on a
            deliberately historical panel.
        max_stale_ticker_pct: Percentage of tickers allowed to have no print in
            the final ``max_staleness_days`` window.

    Returns:
        :class:`PriceLoad` with a clean, forward-filled wide price frame.

    Raises:
        FileNotFoundError: If no cached parquet is present.
        ValueError: If the loaded frame has fewer than 20 tickers with
            enough history to score.
        StalePriceDataError: If the panel, or too much of it, is out of date.
    """
    processed_dir = Path(processed_dir)
    parquet = _resolve_cached_prices(processed_dir)
    prices = pd.read_parquet(parquet)

    # Trim to requested history window (avoids scoring on 20-yr-old data).
    if len(prices) > 0:
        cutoff = prices.index.max() - pd.Timedelta(days=int(max_history_years * 366))
        prices = prices.loc[prices.index >= cutoff]

    # Keep a pre-forward-fill view. _apply_quality_filter ends in
    # .ffill().bfill(), which erases every NaN — so any staleness check run on
    # its output is unreachable code. This bit us: the per-ticker check below
    # was added to stop a repeat of the SPLG incident and could never fire.
    prices_asprinted = prices
    prices = _apply_quality_filter(
        prices,
        min_days=max(policy.factor_lookbacks.momentum, _MIN_HISTORY_DAYS),
        max_missing_pct=_MAX_MISSING_PCT,
    )

    if prices.shape[1] < 20:
        raise ValueError(
            f"Only {prices.shape[1]} tickers passed the quality filter — "
            f"the universe is too small to score. Refresh the price cache."
        )

    prices_asprinted = prices_asprinted.loc[:, prices.columns]
    _assert_total_return_basis(prices, source=parquet.name)
    _assert_prices_fresh(
        prices_asprinted, source=parquet.name,
        max_staleness_days=max_staleness_days,
        max_stale_ticker_pct=max_stale_ticker_pct,
    )

    # Within tolerance the panel still loads, but an individual fund that has
    # stopped printing must not be scored: forward-filling it produces a flat
    # line, which reads as near-zero volatility and ranks it top of the
    # low-volatility factor. Drop it and report it.
    excluded_stale = _stale_tickers(prices_asprinted, max_staleness_days)
    if excluded_stale:
        prices = prices.drop(columns=list(excluded_stale))
        logger.warning(
            "Dropped %d of %d tickers with no print in the last %d days: %s",
            len(excluded_stale), len(prices_asprinted.columns),
            max_staleness_days, ", ".join(sorted(excluded_stale)[:15]),
        )
        if prices.shape[1] < 20:
            raise ValueError(
                f"Only {prices.shape[1]} tickers remain after the staleness "
                f"screen — the universe is too small to score. "
                f"Refresh the price cache."
            )

    return PriceLoad(
        prices=prices,
        source=parquet.name,
        start_date=prices.index.min(),
        end_date=prices.index.max(),
        n_tickers=prices.shape[1],
        excluded_stale=excluded_stale,
    )


def cache_status(
    cache_dir: Path = DEFAULT_IB_CACHE_DIR,
    stale_days: int = 1,
) -> dict[str, object]:
    """Classify the per-ticker parquet cache without touching IB.

    Returns counts for ``current`` / ``stale`` / ``missing`` against the
    full ETF universe, plus ``latest_bar`` (max last-date across all
    per-ticker parquets) and ``n_universe``. Cheap enough to call on
    every applet rerun.

    A ticker is:
      - ``current`` if its cache exists and the latest bar is within
        ``stale_days`` of today,
      - ``stale`` if its cache exists but the gap exceeds ``stale_days``,
      - ``missing`` if there is no readable parquet (absent, empty, or
        unreadable).
    """
    from src.data_collection.comprehensive_etf_list import load_full_universe

    tickers, _ = load_full_universe()
    cache_dir = Path(cache_dir)
    today = pd.Timestamp.now().normalize()

    current = stale = missing = 0
    latest_bar: Optional[pd.Timestamp] = None
    for t in tickers:
        cache_file = cache_dir / f"{t}.parquet"
        if not cache_file.exists():
            missing += 1
            continue
        try:
            df = pd.read_parquet(cache_file)
            if df.empty:
                missing += 1
                continue
            last_date = pd.Timestamp(df.index.max())
            gap_days = (today - last_date).days
            if gap_days <= stale_days:
                current += 1
            else:
                stale += 1
            if latest_bar is None or last_date > latest_bar:
                latest_bar = last_date
        except Exception:  # noqa: BLE001 — unreadable parquet ≈ missing
            missing += 1

    return {
        "n_current": current,
        "n_stale": stale,
        "n_missing": missing,
        "n_universe": len(tickers),
        "latest_bar": latest_bar,
    }


def refresh_prices_from_ib(
    ib_host: str = "127.0.0.1",
    ib_port: int = 4001,
    ib_client_id: int = REFRESH_IB_CLIENT_ID,
    cache_dir: Path = DEFAULT_IB_CACHE_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    duration: str = "5 Y",
    rate_limit_interval: float = 12.0,
    progress_callback: Optional[ProgressCallback] = None,
) -> RefreshResult:
    """Refresh the per-ticker parquet cache via IB Gateway, then rebuild
    the combined price matrix.

    Uses ``IBDataCollector``'s smart classification — CURRENT tickers
    (gap <= stale_days) are skipped entirely, STALE tickers get an
    incremental update, MISSING tickers get a full ``duration``
    download. So a run against an already-up-to-date cache costs
    seconds; a run against a stale cache costs minutes; the first-time
    full download costs hours (rate-limit-bound).

    Args:
        ib_host / ib_port / ib_client_id: Gateway connection details.
            ``ib_client_id`` defaults to :data:`REFRESH_IB_CLIENT_ID`
            so it will not collide with the read-only snapshot connection.
        cache_dir: Where per-ticker parquets live.
        processed_dir: Where the combined ``etf_prices_ib.parquet`` is written.
        duration / rate_limit_interval: Passed to ``IBDataCollector``.
        progress_callback: Optional ``(i, total, ticker) -> None`` — the
            applet uses this to drive a Streamlit progress bar.

    Returns:
        :class:`RefreshResult` summarising the run and giving the path
        to the rebuilt price matrix (which :func:`collect_prices` will
        then re-read).

    Raises:
        RuntimeError: If IB Gateway cannot be connected (bubbles up
            from :func:`src.portfolio.ib_state.connect_read_only`).
    """
    from src.data_collection.comprehensive_etf_list import load_full_universe
    from src.data_collection.ib_data_collector import IBDataCollector
    from src.portfolio.ib_state import connect_read_only

    cache_dir = Path(cache_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    tickers, _ = load_full_universe()
    logger.info("Refreshing %d tickers via IB (client_id=%d)", len(tickers), ib_client_id)

    ib = connect_read_only(host=ib_host, port=ib_port, client_id=ib_client_id)
    try:
        collector = IBDataCollector(
            ib=ib,
            cache_dir=str(cache_dir),
            rate_limit_interval=rate_limit_interval,
            duration=duration,
        )

        pre_status = cache_status(cache_dir=cache_dir)

        # Adapter — collector's callback signature is (i, total, ticker, ok);
        # the applet only cares about (i, total, ticker).
        def _adapter(i: int, total: int, ticker: str, ok: bool) -> None:  # noqa: FBT001
            if progress_callback is not None:
                progress_callback(i, total, ticker)

        prices, _ = collector.collect_universe(tickers, progress_callback=_adapter)
    finally:
        try:
            ib.disconnect()
        except Exception:  # noqa: BLE001
            logger.warning("ib.disconnect() raised — ignored during refresh cleanup")

    out_path = processed_dir / "etf_prices_ib.parquet"
    if prices is not None and not prices.empty:
        prices.to_parquet(out_path)
        logger.info("Saved refreshed price matrix: %s (%s)", out_path, prices.shape)

    return RefreshResult(
        n_current=pre_status["n_current"],
        n_stale=pre_status["n_stale"],
        n_missing=pre_status["n_missing"],
        n_universe=pre_status["n_universe"],
        parquet_path=out_path,
    )


def rebuild_price_matrix(
    cache_dir: Path = DEFAULT_IB_CACHE_DIR,
    out_path: Optional[Path] = None,
    progress_callback=None,
) -> dict:
    """Rebuild the wide processed price matrix from the per-ticker cache.

    Root cause this fixes (2026-08-28): the FMP refresh tops up the
    per-ticker parquets under ``cache_dir``, but the pipeline reads the
    PROCESSED wide matrix (``etf_prices_ib.parquet``), which only the
    nightly IB collector rebuilds. When that cron fails for weeks the
    applet silently scores factors and prices proposals on stale data
    (six weeks stale on 2026-08-28). This function closes the gap:
    call it after any refresh so the matrix the model consumes matches
    the per-ticker cache.

    Args:
        cache_dir: directory of per-ticker ``{TICKER}.parquet`` files.
        out_path: matrix parquet to write. Defaults to
            ``<processed>/etf_prices_ib.parquet``.
        progress_callback: optional ``fn(done, total)`` for UI progress.

    Returns:
        Summary dict: n_tickers, n_days, start, end, out_path.
    """
    from src.data_collection.comprehensive_etf_list import load_full_universe

    cache_dir = Path(cache_dir)
    if out_path is None:
        out_path = DEFAULT_PROCESSED_DIR / "etf_prices_ib.parquet"
    out_path = Path(out_path)

    tickers, _ = load_full_universe()
    series: dict[str, pd.Series] = {}
    total = len(tickers)
    for i, t in enumerate(tickers):
        if progress_callback and i % 200 == 0:
            progress_callback(i, total)
        p = cache_dir / f"{t}.parquet"
        if not p.exists():
            continue
        try:
            df = pd.read_parquet(p, columns=["close"])
        except Exception:  # noqa: BLE001 — unreadable ticker ≈ skip
            continue
        if df.empty:
            continue
        s = df["close"].dropna()
        if s.empty:
            continue
        s.index = pd.to_datetime(s.index)
        series[t] = s[~s.index.duplicated(keep="last")]
    if progress_callback:
        progress_callback(total, total)

    if not series:
        raise ValueError(f"No usable per-ticker parquets under {cache_dir}")

    matrix = pd.DataFrame(series).sort_index()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_parquet(out_path)
    logger.info(
        "Rebuilt price matrix: %d tickers x %d days (%s to %s) -> %s",
        matrix.shape[1], matrix.shape[0],
        matrix.index.min().date(), matrix.index.max().date(), out_path,
    )
    return {
        "n_tickers": int(matrix.shape[1]),
        "n_days": int(matrix.shape[0]),
        "start": matrix.index.min(),
        "end": matrix.index.max(),
        "out_path": str(out_path),
    }


def _resolve_cached_prices(processed_dir: Path) -> Path:
    """Return whichever cached parquet has the newest last bar.

    Historically the priority was db -> ib -> yfinance, but that's wrong
    when the daily cron writes IB parquets and the Databento parquet is
    a stale snapshot. Picking by freshness means whichever collector
    ran most recently wins, without hard-coding an ordering.
    """
    candidates: list[tuple[pd.Timestamp, Path]] = []
    for filename in _PROCESSED_FILENAMES:
        candidate = processed_dir / filename
        if not candidate.exists():
            continue
        try:
            end_date = pd.read_parquet(candidate, columns=[]).index.max()
        except Exception:  # noqa: BLE001 — unreadable ≈ skip
            continue
        if pd.isna(end_date):
            continue
        candidates.append((pd.Timestamp(end_date), candidate))
    if not candidates:
        tried = ", ".join(_PROCESSED_FILENAMES)
        raise FileNotFoundError(
            f"No cached ETF price parquet under {processed_dir!s} "
            f"(tried: {tried}). Run scripts/daily_etf_data.py or the "
            f"'Refresh from IB' option in the Collect tab."
        )
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    freshest_date = candidates[0][0]

    # Prefer the total-return panel outright, provided it is not materially
    # behind the freshest raw one. Basis beats recency: the factors are
    # specified on total return, and every other panel here is raw closes.
    for end_date, path in candidates:
        if path.name == _ADJUSTED_FILENAME and (freshest_date - end_date).days <= 3:
            logger.info(
                "Loading prices from %s (last bar %s) — total-return basis",
                path.name, end_date.date(),
            )
            return path

    winner_date, winner_path = candidates[0]
    logger.warning(
        "Loading prices from %s (last bar %s) — RAW basis. The factors are "
        "specified on total return; %s is absent or stale.",
        winner_path.name, winner_date.date(), _ADJUSTED_FILENAME,
    )
    return winner_path


def _assert_total_return_basis(prices: pd.DataFrame, source: str) -> None:
    """Fail if the panel looks like raw, unadjusted closes.

    An unadjusted share split shows up as a single impossible session. The live
    matrix carried VGT at $-87\\%$ on 2026-04-17, VUG at $-83\\%$ and the whole
    BNY Mellon family at $-67\\%$, all forward splits, and nothing noticed for
    five months because the basis was assumed rather than checked.

    Leveraged, crypto and commodity products genuinely move this far, so a
    small tail is tolerated and only a broad breach is fatal.

    Args:
        prices: wide close panel, dates as index, tickers as columns.
        source: filename, for the error message.

    Raises:
        RawPriceBasisError: if more than ``_MAX_IMPOSSIBLE_PCT`` of ordinary
            funds contain an impossible single-day move.
    """
    if prices.empty or prices.shape[1] < 20:
        return
    try:
        from src.data_collection.etf_filters import is_leveraged_etf
    except ModuleNotFoundError:
        def is_leveraged_etf(_t: str) -> bool:  # type: ignore[misc]
            return False

    ordinary = [
        c for c in prices.columns
        if isinstance(c, str) and not is_leveraged_etf(c)
    ]
    if not ordinary:
        return
    returns = prices[ordinary].pct_change()
    breached = (returns.abs() > _IMPOSSIBLE_DAILY_MOVE).any()
    pct = 100.0 * float(breached.mean())
    if pct > _MAX_IMPOSSIBLE_PCT:
        worst = sorted(breached[breached].index)[:12]
        raise RawPriceBasisError(
            f"{source}: {int(breached.sum())} of {len(ordinary)} ordinary funds "
            f"({pct:.1f}%) contain a single-day move over "
            f"{_IMPOSSIBLE_DAILY_MOVE:.0%} (limit {_MAX_IMPOSSIBLE_PCT:.0f}%). "
            f"Examples: {', '.join(worst)}. This panel is raw, not total-return: "
            f"rebuild it from FMP historical-price-eod/dividend-adjusted. Scoring "
            f"on raw prices ranks split-affected funds at the bottom of momentum."
        )
    if breached.any():
        logger.info(
            "%s: %d of %d ordinary funds have an outsized session within "
            "tolerance (%.1f%% <= %.0f%%) — crypto/commodity products: %s",
            source, int(breached.sum()), len(ordinary), pct, _MAX_IMPOSSIBLE_PCT,
            ", ".join(sorted(breached[breached].index)[:8]),
        )


class RawPriceBasisError(RuntimeError):
    """Raised when a price panel is raw where total-return was required.

    Deliberately fatal. Raw closes carry unadjusted splits, which rank the
    affected funds at the bottom of momentum, and omit dividends, which
    understates every fund by its yield. Both were live until 2026-09-12: VGT's
    true twelve-month return was +22% while the matrix reported -85%, putting
    the Vanguard technology fund last of 577 on momentum.
    """


class StalePriceDataError(RuntimeError):
    """Raised when the price cache is too old to score a live portfolio.

    Deliberately fatal. If the data is not there, the strategy must not run —
    stale prices produce stale scores, and stale scores produce real orders.
    Two ways this triggered before the guard existed (2026-09-12):
    the processed matrix was 16 calendar days behind while the applet scored
    happily, and SPLG's last print in it was 2025-10-30 — ten months stale for
    an $80bn fund that was still being ranked.
    """


def _stale_tickers(
    prices: pd.DataFrame,
    max_staleness_days: int,
) -> dict[str, str]:
    """Return ``{ticker: reason}`` for columns with no print in the window.

    Must be given the price frame **as printed** — before any forward-fill.
    A forward-filled frame has no NaN left, so every column looks fresh and
    this returns empty regardless of the underlying data.

    Args:
        prices: wide price frame as printed, dates as index. NaN means no
            print on that date.
        max_staleness_days: calendar-day window ending at the newest bar.

    Returns:
        Mapping of stale ticker to a reason string. Empty if all fresh.
    """
    if prices.empty:
        return {}
    last_bar = pd.Timestamp(prices.index.max()).normalize()
    window = prices.loc[last_bar - pd.Timedelta(days=max_staleness_days):]
    stale = ~window.notna().any()
    out: dict[str, str] = {}
    for ticker in stale[stale].index:
        printed = prices[ticker].last_valid_index()
        if printed is None:
            out[ticker] = "no print at all in the loaded window"
        else:
            lag = (last_bar - pd.Timestamp(printed).normalize()).days
            out[ticker] = f"last print {pd.Timestamp(printed).date()} ({lag}d stale)"
    return out


def _assert_prices_fresh(
    prices: pd.DataFrame,
    source: str,
    max_staleness_days: int,
    max_stale_ticker_pct: float,
) -> None:
    """Fail loudly if the price panel is too old, or too much of it is.

    Two separate checks, because they fail differently. A stale *panel* means
    the whole feed has stopped. Stale *tickers* inside a fresh panel mean
    individual funds have stopped updating while the file keeps growing — the
    SPLG case, which no panel-level check can see.

    Must be given the price frame **as printed**, before any forward-fill.
    Passing a forward-filled frame silently disables the per-ticker check.

    Args:
        prices: wide price frame as printed (NaN = no print), dates as index.
        source: filename, for the error message.
        max_staleness_days: calendar days the newest bar may lag today.
        max_stale_ticker_pct: percentage of tickers allowed to have no print in
            the final ``max_staleness_days`` window.

    Raises:
        StalePriceDataError: if either check fails.
    """
    if prices.empty:
        raise StalePriceDataError(f"{source}: price frame is empty")

    last_bar = pd.Timestamp(prices.index.max()).normalize()
    lag_days = (pd.Timestamp.today().normalize() - last_bar).days
    if lag_days > max_staleness_days:
        raise StalePriceDataError(
            f"{source}: newest bar is {last_bar.date()}, {lag_days} calendar days old "
            f"(limit {max_staleness_days}). Refresh the price cache before scoring; "
            f"scoring on stale prices produces stale orders."
        )

    stale = _stale_tickers(prices, max_staleness_days)
    stale_pct = 100.0 * len(stale) / prices.shape[1]
    if stale_pct > max_stale_ticker_pct:
        worst = sorted(stale)[:15]
        raise StalePriceDataError(
            f"{source}: {len(stale)} of {prices.shape[1]} tickers "
            f"({stale_pct:.1f}%) have no print in the last {max_staleness_days} days "
            f"(limit {max_stale_ticker_pct:.0f}%). Examples: {', '.join(worst)}. "
            f"Refresh the cache, or exclude these funds deliberately."
        )
    if stale:
        logger.warning(
            "%s: %d tickers stale within tolerance (%.1f%% <= %.0f%%): %s",
            source, len(stale), stale_pct, max_stale_ticker_pct,
            ", ".join(sorted(stale)[:15]),
        )


def _apply_quality_filter(
    prices: pd.DataFrame,
    min_days: int,
    max_missing_pct: float,
) -> pd.DataFrame:
    """Keep tickers with enough history and low missing-value rate.

    Forward-fills then back-fills small gaps. Mirrors the historic
    behaviour of ``s2_collect.apply_quality_filter`` but reads its
    thresholds from arguments rather than magic constants.
    """
    if prices.empty:
        return prices
    missing_pct = prices.isnull().sum() / len(prices) * 100
    keep = (prices.count() >= min_days) & (missing_pct < max_missing_pct)
    filtered = prices.loc[:, keep].ffill().bfill()
    logger.info(
        "Quality filter: %d -> %d tickers (min_days=%d, max_missing=%.1f%%)",
        prices.shape[1], filtered.shape[1], min_days, max_missing_pct,
    )
    return filtered


# ────────────────────────────────────────────────────────────────
# 2. Score
# ────────────────────────────────────────────────────────────────

def score_factors(
    prices: pd.DataFrame,
    policy: SmartBetaPolicy,
    expense_ratios: Optional[pd.Series] = None,
    dividend_yields: Optional[pd.Series] = None,
    use_curated: bool = True,
) -> ScoringResult:
    """Compute per-factor scores + weighted-geometric-mean integration.

    Applies the standard smart-beta filter (drop leveraged / inverse
    ETFs) before scoring so a Direxion 3× fund never dominates the
    momentum quintile.

    If neither expense_ratios nor dividend_yields is provided (or both
    are all-NaN), the value factor is dropped and its weight
    redistributed proportionally to the remaining factors. When either
    is provided, the value factor is included — `ValueFactor` handles
    the blend internally.

    Args:
        prices: Wide DataFrame (dates × tickers).
        policy: Active policy (factor weights + per-factor lookbacks).
        expense_ratios: Optional Series (ticker → decimal expense
            ratio, e.g. 0.0045 for 45 bps). Missing tickers are
            imputed to the median before the value factor runs.
        dividend_yields: Optional Series (ticker → trailing distribution
            yield as a decimal, e.g. 0.025 for 2.5%). When present the
            value factor uses the yield + expense-ratio blend.

    Returns:
        :class:`ScoringResult` with combined scores, per-factor
        breakdown, the *actually used* weights, and the surviving
        universe.
    """
    all_tickers = prices.columns.tolist()
    # Full smart-beta universe screen: leverage/inverse + commodity + currency
    # + volatility products. Matches the operator's design intent stated
    # 2026-07-10. Diagnostic scripts must apply the same screen to be a
    # fair simulation of live behaviour. Tests may pass `use_curated=False`
    # to bypass the curated-list restriction when scoring synthetic tickers
    # not on the hand-picked list.
    basic_tickers = filter_universe(all_tickers, use_curated=use_curated)
    excluded = len(all_tickers) - len(basic_tickers)
    logger.info(
        "Universe: %d -> %d after smart-beta screen (%d dropped: "
        "leveraged/inverse/commodity/currency/vol)",
        len(all_tickers), len(basic_tickers), excluded,
    )
    # Price-history screen: a dead, frozen or noise series is not a fund.
    # Added 2026-09-12 after RSPI (decayed to $0.0003) and GMM reached the
    # top-30 on momentum. See src/data_collection/series_hygiene.py.
    prices_basic, unhealthy = drop_unhealthy_series(prices[basic_tickers], drop_stale=True)
    if unhealthy:
        logger.warning(
            "Universe: %d -> %d after series-hygiene screen; dropped %s",
            len(basic_tickers), prices_basic.shape[1], sorted(unhealthy),
        )

    lookbacks = policy.factor_lookbacks
    momentum = MomentumFactor(
        lookback=lookbacks.momentum,
        skip_recent=lookbacks.momentum_skip_recent,
    ).calculate(prices_basic)
    quality = QualityFactor(lookback=lookbacks.quality).calculate(prices_basic)
    volatility = VolatilityFactor(lookback=lookbacks.volatility).calculate(prices_basic)

    weights = dict(policy.factor_weights.as_dict())
    factor_dict: dict[str, pd.Series] = {
        "momentum": momentum,
        "quality": quality,
        "volatility": volatility,
    }

    er_present = expense_ratios is not None and expense_ratios.notna().sum() > 0
    dy_present = dividend_yields is not None and dividend_yields.notna().sum() > 0

    if er_present:
        median_er = expense_ratios.dropna().median()
        aligned_er = expense_ratios.reindex(prices_basic.columns).fillna(median_er)
        aligned_dy = None
        if dy_present:
            # No median imputation on yield: 0.0 is a legitimate value
            # (many ETFs don't pay dividends). Missing = we truly don't
            # know, so pass NaN through for the factor to skip.
            aligned_dy = dividend_yields.reindex(prices_basic.columns)
        # Use the full ValueFactor (blend) not SimplifiedValueFactor when
        # yields are available; falls back to ER-only inside the class
        # when aligned_dy is None or all-NaN.
        from src.factors import ValueFactor
        factor_dict["value"] = ValueFactor().calculate(
            prices=prices_basic,
            expense_ratios=aligned_er,
            dividend_yields=aligned_dy,
        )
    else:
        logger.info(
            "No expense ratios provided — value factor skipped, "
            "weight redistributed proportionally to remaining factors."
        )
        weights.pop("value", None)
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}

    factor_df = pd.DataFrame(factor_dict)
    combined = FactorIntegrator(factor_weights=weights).integrate(factor_df)

    return ScoringResult(
        combined_scores=combined,
        factor_scores=factor_df,
        active_weights=weights,
        universe=tuple(prices_basic.columns.tolist()),
        excluded_unhealthy=dict(unhealthy),
    )


# ────────────────────────────────────────────────────────────────
# 3. Optimise
# ────────────────────────────────────────────────────────────────

_OPTIMIZERS = {"mvo", "rankbased", "minvar", "simple"}


def optimize_portfolio(
    scoring: ScoringResult,
    prices: pd.DataFrame,
    policy: SmartBetaPolicy,
    optimizer_type: str = "rankbased",
) -> pd.Series:
    """Run the configured optimizer over the integrated scores.

    Weight bounds and target position count come from the policy.
    ``optimizer_type`` selects between the four available implementations in
    :mod:`src.portfolio.optimizer`. ``rankbased`` is the live strategy and the
    one the technical document tests; the other three are available but no
    backtest in this repo supports them.

    Note that ``rankbased`` takes only ``num_positions`` — it does **not**
    receive ``policy.min_weight`` / ``max_weight``. With ``num_positions=30``
    the exponential scheme pins the weight range at 1.97%-5.19% analytically,
    so the policy bounds are decorative on this path.

    Args:
        scoring: Output of :func:`score_factors`.
        prices: Same wide price frame — some optimizers need it for
            covariance / return estimation.
        policy: Active policy (num_positions, min/max weight).
        optimizer_type: One of ``mvo``, ``rankbased``, ``minvar``, ``simple``.

    Returns:
        Series of ticker → target weight. Sums to 1.0.
    """
    if optimizer_type not in _OPTIMIZERS:
        raise ValueError(
            f"Unknown optimizer_type {optimizer_type!r} — expected one of {sorted(_OPTIMIZERS)}"
        )

    scores = scoring.combined_scores.reindex(list(scoring.universe)).dropna()
    n = policy.num_positions

    if optimizer_type == "mvo":
        return MeanVarianceOptimizer(
            num_positions=n,
            lookback=policy.factor_lookbacks.volatility,
            risk_aversion=policy.risk_aversion,
            use_factor_scores_as_alpha=True,
            min_weight=policy.min_weight,
            max_weight=policy.max_weight,
        ).optimize(scores, prices[list(scoring.universe)])

    if optimizer_type == "rankbased":
        return RankBasedOptimizer(
            num_positions=n,
            weighting_scheme="exponential",
        ).optimize(scores)

    if optimizer_type == "minvar":
        return MinVarianceOptimizer(
            num_positions=n,
            lookback=policy.factor_lookbacks.volatility,
        ).optimize(scores, prices[list(scoring.universe)])

    return SimpleOptimizer(num_positions=n).optimize(scores)


# ────────────────────────────────────────────────────────────────
# 4. Portfolio-level diagnostics — used by the applet + trade sizer
# ────────────────────────────────────────────────────────────────

def portfolio_volatility(
    target_weights: pd.Series,
    prices: pd.DataFrame,
    trading_days: int = 252,
) -> float:
    """Ex-ante annualised volatility of the target portfolio.

    Returns ``float('nan')`` when insufficient price history is available.
    """
    tickers = [t for t in target_weights.index if t in prices.columns]
    if len(tickers) < len(target_weights) or len(prices) < 60:
        return float("nan")
    rets = prices[tickers].pct_change().dropna()
    if rets.empty:
        return float("nan")
    cov = rets.cov() * trading_days
    w = target_weights[tickers].values
    return float(np.sqrt(w @ cov.values @ w))


def portfolio_hhi(target_weights: pd.Series) -> float:
    """Herfindahl-Hirschman Index — concentration measure in [1/n, 1]."""
    return float((target_weights ** 2).sum())
