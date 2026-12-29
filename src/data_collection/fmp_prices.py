"""Dividend-adjusted ETF prices from FMP — the strategy's only price source.

Interactive Brokers is used for the account and for orders, never for prices
(operator decision 2026-09-15). This module keeps a per-ticker cache of FMP's
``historical-price-eod/dividend-adjusted`` series for the funds the policy names
and builds the wide panel the pipeline loads, ``processed/etf_prices_adjusted.parquet``.

Columns are FMP symbols (``ACWD.L`` is the LSE USD line). Dates are tz-naive,
one row per trading day of the calendar reference (the policy benchmark).

Why a refresh re-checks history
-------------------------------
A dividend-adjusted series is rescaled backwards every time a fund goes
ex-dividend. Probed 2026-09-15: SCHD's 2024-10-15 close was 28.57 raw and 26.80
adjusted, and the adjusted figure falls again at every later distribution.
Appending new bars to an old cache would splice two adjustment bases — the same
species of defect as the 2026-09-12 raw/adjusted cache splice. So every top-up
re-fetches an overlap window, and if any overlapping close moved by more than
FMP's one-cent rounding, the ticker's full history is fetched again.

Freshness
---------
The panel is current when it holds every fund asked for and its last bar
reaches the most recent weekday whose end-of-day bar should be published, or
when a refresh has already asked FMP since that point (so an exchange holiday
cannot force refreshes forever). A panel whose last bar is after that session
is not current: the bar is an unfinished session's price, not a close, and is
never cached. Exchange holidays are not modelled.
"""

from __future__ import annotations

import json
import os
import time as _time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import requests

from src.data_collection.series_hygiene import restrict_to_trading_days
from src.utils.logging_config import get_logger
from src.utils.market_hours import ET

logger = get_logger(__name__)

FMP_ADJUSTED_URL = (
    "https://financialmodelingprep.com/stable/historical-price-eod/dividend-adjusted"
)
DATA_ROOT = Path.home() / "trade_data" / "ETFTrader"
DEFAULT_CACHE_DIR = DATA_ROOT / "fmp_adjusted"
DEFAULT_PROCESSED_DIR = DATA_ROOT / "processed"
PANEL_FILENAME = "etf_prices_adjusted.parquet"
STATE_FILENAME = "price_refresh_state.json"

# First date requested for a new ticker. Matches the research panel the
# technical document's results ran on, so a rebuilt panel spans the same window.
HISTORY_START = "2009-01-01"
# Calendar days re-fetched behind the cached last bar on every top-up. Two weeks
# gives about nine overlapping sessions, enough to see a rescale across a holiday.
OVERLAP_DAYS = 14
# FMP rounds adjusted closes to the cent. An overlapping close that moved by more
# than that rounding means the series was rescaled by a new distribution, so the
# full history is re-fetched. A smaller rescale is below the data's own precision.
RESCALE_TOLERANCE = 0.011
# When a session's end-of-day bar is assumed to be published: two hours after
# the 16:00 ET New York close, which is also after the 16:30 London close. An assumption, not verified against FMP documentation; a
# late publication only means "current" arrives at the next refresh.
EOD_PUBLISHED_ET = time(18, 0)
DEFAULT_WORKERS = 5
REQUEST_TIMEOUT_SEC = 45.0
MAX_ATTEMPTS = 3
RETRY_BACKOFF_SEC = 2.0

ACTION_CURRENT = "current"
ACTION_NEW = "new"
ACTION_APPENDED = "appended"
ACTION_REFETCHED = "refetched"
ACTION_NO_NEW_DATA = "no_new_data"
ACTION_FAILED = "failed"

ProgressCallback = Callable[[int, int, str], None]
Fetcher = Callable[[str, str, str], Optional[pd.DataFrame]]


class FmpPriceError(RuntimeError):
    """Raised when a refresh cannot produce a trustworthy panel.

    Deliberately fatal: a panel built with no API key, or without its calendar
    reference, would load and be traded on data nobody checked.
    """


@dataclass(frozen=True)
class TickerRefresh:
    """What a refresh did for one ticker.

    Attributes:
        ticker: fund symbol.
        action: one of the ``ACTION_*`` constants.
        rows: rows in the cache after the refresh (0 if none).
    """

    ticker: str
    action: str
    rows: int = 0


@dataclass(frozen=True)
class PriceDataStatus:
    """Whether the price panel is current enough to load.

    Attributes:
        is_current: True if loading and scoring may proceed.
        reason: plain-language explanation for the app.
        expected_session: most recent session whose bar should be published.
        panel_end: last bar in the panel, or None if there is no panel.
        n_tickers: funds in the panel at the last refresh, or None if unknown.
        refreshed_at: when the last refresh started (US/Eastern), or None.
    """

    is_current: bool
    reason: str
    expected_session: pd.Timestamp
    panel_end: Optional[pd.Timestamp] = None
    n_tickers: Optional[int] = None
    refreshed_at: Optional[datetime] = None


@dataclass(frozen=True)
class RefreshSummary:
    """Outcome of :func:`refresh_prices`.

    Attributes:
        n_requested: symbols asked for (including the calendar reference).
        counts: number of tickers per action.
        failed: tickers FMP returned nothing usable for.
        panel_end: last bar in the rebuilt panel.
        n_panel_tickers: funds in the rebuilt panel.
        elapsed_sec: wall-clock duration in seconds.
    """

    n_requested: int
    counts: dict[str, int]
    failed: tuple[str, ...]
    panel_end: pd.Timestamp
    n_panel_tickers: int
    elapsed_sec: float


def expected_last_session(now: Optional[datetime] = None) -> pd.Timestamp:
    """Most recent weekday whose end-of-day bar should already be published.

    Args:
        now: aware datetime in any zone; defaults to the current time.

    Returns:
        Session date (tz-naive, midnight). Holidays are not modelled.
    """
    now_et = now.astimezone(ET) if now is not None else datetime.now(ET)
    day = now_et.date()
    if now_et.time() < EOD_PUBLISHED_ET:
        day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return pd.Timestamp(day)


def _publication_time(session: pd.Timestamp) -> datetime:
    """When the end-of-day bar for ``session`` is assumed to be published."""
    return datetime.combine(session.date(), EOD_PUBLISHED_ET, tzinfo=ET)


def _rows_to_frame(rows: object) -> pd.DataFrame:
    """Convert an FMP payload to a frame with ``adj_close`` and ``volume``.

    Returns an empty frame (same columns) when the payload holds no usable rows.
    """
    empty = pd.DataFrame(
        {"adj_close": pd.Series(dtype=float), "volume": pd.Series(dtype=float)},
        index=pd.DatetimeIndex([], name="date"),
    )
    if isinstance(rows, dict):
        rows = rows.get("historical", [])
    if not isinstance(rows, list) or not rows:
        return empty
    raw = pd.DataFrame(rows)
    if "date" not in raw.columns or "adjClose" not in raw.columns:
        return empty
    frame = pd.DataFrame({
        "adj_close": pd.to_numeric(raw["adjClose"], errors="coerce").to_numpy(),
        "volume": (pd.to_numeric(raw["volume"], errors="coerce").to_numpy()
                   if "volume" in raw.columns else float("nan")),
    }, index=pd.DatetimeIndex(pd.to_datetime(raw["date"], errors="coerce"), name="date"))
    frame = frame[frame.index.notna() & frame["adj_close"].notna()]
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame


def fetch_adjusted(ticker: str, api_key: str, start: str) -> Optional[pd.DataFrame]:
    """Fetch one fund's dividend-adjusted daily history from ``start`` to today.

    Retries on HTTP 429 and 5xx with a linear back-off.

    Args:
        ticker: fund symbol.
        api_key: FMP key.
        start: first date requested, ``YYYY-MM-DD``.

    Returns:
        Frame indexed by session date with ``adj_close`` and ``volume``; an
        empty frame if FMP has no rows; None if the request failed.
    """
    params = {"symbol": ticker, "from": start, "apikey": api_key}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = requests.get(FMP_ADJUSTED_URL, params=params, timeout=REQUEST_TIMEOUT_SEC)
        except requests.RequestException as exc:
            logger.warning("%s: FMP request failed (attempt %d): %s", ticker, attempt, exc)
            _time.sleep(RETRY_BACKOFF_SEC * attempt)
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            logger.info("%s: FMP HTTP %d (attempt %d)", ticker, resp.status_code, attempt)
            _time.sleep(RETRY_BACKOFF_SEC * attempt)
            continue
        if resp.status_code != 200:
            logger.info("%s: FMP HTTP %d — no data", ticker, resp.status_code)
            return None
        try:
            return _rows_to_frame(resp.json())
        except ValueError:
            logger.warning("%s: FMP returned a body that is not JSON", ticker)
            return None
    logger.warning("%s: FMP gave up after %d attempts", ticker, MAX_ATTEMPTS)
    return None


def _read_cache(path: Path) -> Optional[pd.DataFrame]:
    """Read a per-ticker cache file; None if absent, empty or unreadable."""
    if not path.exists():
        return None
    try:
        frame = pd.read_parquet(path)
    except (OSError, ValueError) as exc:
        logger.warning("%s: unreadable cache file, treating as missing: %s", path.name, exc)
        return None
    return None if frame.empty else frame.sort_index()


def _write_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Write a parquet via a temporary file so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp)
    os.replace(tmp, path)


def _completed(frame: Optional[pd.DataFrame], expected_session: pd.Timestamp,
               ) -> Optional[pd.DataFrame]:
    """Drop bars after ``expected_session``.

    While a market is open FMP serves the current session's price as that day's
    bar. It is not a close, and once cached it would read as one: the cache
    would look current, no request would replace it, and proposals would be
    priced off it. Found 2026-12-29.
    """
    if frame is None:
        return None
    return frame.loc[frame.index <= expected_session]


def refresh_ticker(
    ticker: str,
    api_key: str,
    cache_dir: Path,
    expected_session: pd.Timestamp,
    fetch: Fetcher = fetch_adjusted,
) -> TickerRefresh:
    """Bring one ticker's cache up to ``expected_session`` on a single basis.

    A cache that already reaches the session makes no request. Otherwise an
    overlap window is fetched: unchanged overlap closes mean new bars are
    appended; a moved close (a dividend rescale) or no overlap at all means the
    full history is fetched again and replaces the cache. Bars after
    ``expected_session`` are never written, and a cache that already holds one
    (written before this rule) is refetched.

    Args:
        ticker: fund symbol.
        api_key: FMP key.
        cache_dir: directory of per-ticker parquet files.
        expected_session: session the cache should reach.
        fetch: fetch function, injectable for tests.

    Returns:
        :class:`TickerRefresh` describing the action taken.
    """
    path = Path(cache_dir) / f"{ticker}.parquet"
    cached = _read_cache(path)

    if cached is None:
        full = _completed(fetch(ticker, api_key, HISTORY_START), expected_session)
        if full is None or full.empty:
            return TickerRefresh(ticker, ACTION_FAILED)
        _write_atomic(full, path)
        return TickerRefresh(ticker, ACTION_NEW, len(full))

    last_bar = pd.Timestamp(cached.index.max())
    if last_bar > expected_session:   # an unfinished session's price was cached
        logger.warning("%s: cache holds %s, after the last completed session %s; refetching",
                       ticker, last_bar.date(), expected_session.date())
        full = _completed(fetch(ticker, api_key, HISTORY_START), expected_session)
        if full is None or full.empty:
            return TickerRefresh(ticker, ACTION_FAILED, len(cached))
        _write_atomic(full, path)
        return TickerRefresh(ticker, ACTION_REFETCHED, len(full))
    if last_bar == expected_session:
        return TickerRefresh(ticker, ACTION_CURRENT, len(cached))

    start = (last_bar - pd.Timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d")
    recent = _completed(fetch(ticker, api_key, start), expected_session)
    if recent is None:
        return TickerRefresh(ticker, ACTION_FAILED, len(cached))
    if recent.empty:
        return TickerRefresh(ticker, ACTION_NO_NEW_DATA, len(cached))

    overlap = cached.index.intersection(recent.index)
    moved = (
        not len(overlap)
        or float((recent.loc[overlap, "adj_close"]
                  - cached.loc[overlap, "adj_close"]).abs().max()) > RESCALE_TOLERANCE
    )
    if moved:
        full = _completed(fetch(ticker, api_key, HISTORY_START), expected_session)
        if full is None or full.empty:
            return TickerRefresh(ticker, ACTION_FAILED, len(cached))
        _write_atomic(full, path)
        return TickerRefresh(ticker, ACTION_REFETCHED, len(full))

    newer = recent.loc[recent.index > last_bar]
    if newer.empty:
        return TickerRefresh(ticker, ACTION_NO_NEW_DATA, len(cached))
    combined = pd.concat([cached, newer]).sort_index()
    _write_atomic(combined, path)
    return TickerRefresh(ticker, ACTION_APPENDED, len(combined))


def build_panel(
    symbols: list[str], calendar_reference: str, cache_dir: Path = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """Assemble the adjusted-close panel from the per-symbol cache.

    Args:
        symbols: FMP symbols to include; those with no cache file are skipped.
        calendar_reference: symbol whose trading days define the rows.
        cache_dir: directory of per-symbol parquet files.

    Returns:
        Dates x symbols, adjusted closes, on the reference's trading days.

    Raises:
        FmpPriceError: if the calendar reference has no cached history.
    """
    closes: dict[str, pd.Series] = {}
    for symbol in symbols:
        cached = _read_cache(Path(cache_dir) / f"{symbol}.parquet")
        if cached is not None:
            closes[symbol] = cached["adj_close"]
    if calendar_reference not in closes:
        raise FmpPriceError(
            f"{calendar_reference} has no cached history, so the panel has no market "
            f"calendar; it was not built"
        )
    panel = pd.DataFrame(closes).sort_index()
    panel, dropped = restrict_to_trading_days(panel, reference=calendar_reference)
    if dropped:
        logger.info("dropped %d non-market rows from the price panel", dropped)
    return panel


def _read_state(processed_dir: Path) -> dict:
    """Read the last refresh record; empty dict if there is none."""
    path = Path(processed_dir) / STATE_FILENAME
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("unreadable refresh record %s, treating as absent: %s", path, exc)
        return {}


def refresh_prices(
    symbols: list[str],
    calendar_reference: str,
    api_key: Optional[str] = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    workers: int = DEFAULT_WORKERS,
    now: Optional[datetime] = None,
    progress_callback: Optional[ProgressCallback] = None,
    fetch: Fetcher = fetch_adjusted,
) -> RefreshSummary:
    """Refresh the per-symbol cache from FMP and rebuild the adjusted panel.

    The panel holds exactly ``symbols`` plus the calendar reference. The
    progress callback is called from the calling thread, so a Streamlit
    progress bar can be updated from it.

    Args:
        symbols: FMP symbols to refresh.
        calendar_reference: symbol whose trading days define the panel rows;
            always refreshed.
        api_key: FMP key; defaults to the ``FMP_API_KEY`` environment variable.
        cache_dir: directory of per-symbol parquet files.
        processed_dir: where the panel and the refresh record are written.
        workers: parallel requests.
        now: evaluation time, for tests; defaults to the current time.
        progress_callback: ``(done, total, symbol)``.
        fetch: fetch function, injectable for tests.

    Returns:
        :class:`RefreshSummary`.

    Raises:
        FmpPriceError: with no API key, or if the calendar reference fails.
    """
    key = api_key or os.environ.get("FMP_API_KEY")
    if not key:
        raise FmpPriceError("FMP_API_KEY is not set — add it to .env")

    wanted = sorted({s.upper() for s in symbols} | {calendar_reference.upper()})
    reference = calendar_reference.upper()
    started = now.astimezone(ET) if now is not None else datetime.now(ET)
    expected = expected_last_session(started)
    cache_dir = Path(cache_dir)
    processed_dir = Path(processed_dir)
    t0 = _time.perf_counter()

    results: dict[str, TickerRefresh] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(refresh_ticker, t, key, cache_dir, expected, fetch): t
            for t in wanted
        }
        for done, future in enumerate(as_completed(futures), 1):
            ticker = futures[future]
            try:
                results[ticker] = future.result()
            except (OSError, ValueError, KeyError) as exc:
                logger.warning("%s: refresh raised, marked failed: %s", ticker, exc)
                results[ticker] = TickerRefresh(ticker, ACTION_FAILED)
            if progress_callback is not None:
                progress_callback(done, len(wanted), ticker)

    if results[reference].action == ACTION_FAILED:
        raise FmpPriceError(
            f"{reference} could not be fetched from FMP — the panel has no "
            f"market calendar, so it was not rebuilt"
        )

    panel = build_panel(wanted, reference, cache_dir)
    _write_atomic(panel, processed_dir / PANEL_FILENAME)

    counts: dict[str, int] = {}
    for result in results.values():
        counts[result.action] = counts.get(result.action, 0) + 1
    failed = tuple(sorted(t for t, r in results.items() if r.action == ACTION_FAILED))
    panel_end = pd.Timestamp(panel.index.max())
    state = {
        "symbols": wanted,
        "refreshed_at": started.isoformat(),
        "expected_session": expected.strftime("%Y-%m-%d"),
        "panel_end": panel_end.strftime("%Y-%m-%d"),
        "n_tickers": int(panel.shape[1]),
        "counts": counts,
        "failed": list(failed),
    }
    (processed_dir / STATE_FILENAME).write_text(json.dumps(state, indent=2), encoding="utf-8")

    summary = RefreshSummary(
        n_requested=len(wanted), counts=counts, failed=failed,
        panel_end=panel_end, n_panel_tickers=int(panel.shape[1]),
        elapsed_sec=_time.perf_counter() - t0,
    )
    logger.info(
        "FMP refresh: %d funds in %.0fs, panel %d funds to %s, %s",
        summary.n_requested, summary.elapsed_sec, summary.n_panel_tickers,
        panel_end.date(), counts,
    )
    return summary


def price_data_status(
    symbols: list[str],
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    now: Optional[datetime] = None,
) -> PriceDataStatus:
    """Decide whether the panel is current enough to load.

    Args:
        symbols: FMP symbols the strategy needs.
        processed_dir: where the panel and the refresh record live.
        now: evaluation time, for tests; defaults to the current time.

    Returns:
        :class:`PriceDataStatus`. Not current when there is no panel, when the
        panel was not built by an FMP refresh, when it lacks a needed symbol,
        when the last bar is after the last completed session (an unfinished
        session's price), or when the last bar is behind the last completed
        session and FMP has not been asked since that session's bar was due.
    """
    now_et = now.astimezone(ET) if now is not None else datetime.now(ET)
    expected = expected_last_session(now_et)
    processed_dir = Path(processed_dir)
    state = _read_state(processed_dir)
    refreshed_at = (datetime.fromisoformat(state["refreshed_at"])
                    if state.get("refreshed_at") else None)
    common = dict(expected_session=expected, n_tickers=state.get("n_tickers"),
                  refreshed_at=refreshed_at)

    panel_path = processed_dir / PANEL_FILENAME
    if not panel_path.exists():
        return PriceDataStatus(False, "there is no price panel yet", **common)
    panel_cols = pd.read_parquet(panel_path).columns
    panel_end = pd.Timestamp(pd.read_parquet(panel_path, columns=[]).index.max()).normalize()
    common["panel_end"] = panel_end

    if "symbols" not in state:
        return PriceDataStatus(
            False, "the panel was not built by an FMP refresh of the strategy's funds — "
                   "refresh once to rebuild it", **common)
    missing = sorted({s.upper() for s in symbols} - set(panel_cols))
    if missing:
        return PriceDataStatus(
            False, f"the panel has no series for {', '.join(missing)}", **common)
    if panel_end > expected:
        return PriceDataStatus(
            False, f"the panel ends {panel_end.date()}, after the last completed session "
                   f"{expected.date()}: that bar is an unfinished session's price, not a "
                   f"close. Refresh to replace it", **common)
    if panel_end == expected:
        return PriceDataStatus(
            True, f"prices run to {panel_end.date()}, the last completed session", **common)
    if refreshed_at is not None and refreshed_at >= _publication_time(expected):
        return PriceDataStatus(
            True, f"FMP has no bar for {expected.date()} (holiday or late publication); "
                  f"last checked {refreshed_at:%Y-%m-%d %H:%M} ET", **common)
    return PriceDataStatus(
        False, f"prices run to {panel_end.date()} but the last completed session is "
               f"{expected.date()}", **common)
