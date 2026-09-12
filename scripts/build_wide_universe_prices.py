"""Build the widest defensible ETF universe: adjusted prices AND volume.

Why
---
The strategy universe is 632 funds, cut from 5,020 by a hand-written curated list
that removes 4,303 names — 86% of the opportunity set, and more than the
leveraged, category, history and hygiene screens remove combined (74). Of those
excluded, 1,433 have five or more years of history and still trade. The list was
also written in 2026 and applied to 2011-2026 history, so it carries unquantified
selection bias in the strategy's favour.

This builds a candidate set from *principled* screens only, and fetches volume
alongside price so that tradeability can be judged **point-in-time** rather than
from a current AUM snapshot. Filtering historical eligibility on today's AUM
would be look-ahead: a fund at $500m today may have been $20m in 2013.

Screens applied upstream of this script (see the caller): not leveraged/inverse,
not an excluded category, >= 252 trading days, still printing. AUM and expense
ratio are used only to size the candidate list; the binding liquidity test is the
trailing dollar-volume screen applied at each rebalance by the consumer.

NOTE on units: `etf_fundamentals.expense_ratio` is in PERCENT (SPY = 0.09), not
the decimal the ValueFactor docstring claims. Harmless there because the factor
z-scores before blending, but do not compare it to a decimal threshold.

Output
------
  <out>_adjclose.parquet   dates x tickers, dividend-adjusted closes
  <out>_dollarvol.parquet  dates x tickers, adjusted close x volume

Usage
-----
    python scripts/build_wide_universe_prices.py --tickers-file LIST [--out-prefix P]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_collection.series_hygiene import restrict_to_trading_days  # noqa: E402
from src.utils.logging_config import get_logger  # noqa: E402

logger = get_logger(__name__)

_BASE = "https://financialmodelingprep.com/stable/historical-price-eod/dividend-adjusted"
DEFAULT_PREFIX = Path.home() / "trade_data" / "ETFTrader" / "processed" / "wide_universe"
_SLEEP = 0.12
_START = "2009-01-01"


def fetch_adj_and_volume(
    symbol: str, api_key: str, timeout: float = 45.0,
) -> tuple[pd.Series, pd.Series] | None:
    """Fetch one fund's dividend-adjusted close and its dollar volume.

    Args:
        symbol: ETF ticker.
        api_key: FMP key.
        timeout: HTTP timeout in seconds.

    Returns:
        ``(adj_close, dollar_volume)`` as tz-naive ascending Series named
        ``symbol``, or None on failure/empty.
    """
    url = (f"{_BASE}?symbol={urllib.parse.quote(symbol)}"
           f"&from={_START}&apikey={api_key}")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            rows = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"{symbol}: {type(exc).__name__}: {exc}")
        return None

    if not isinstance(rows, list) or not rows:
        return None
    df = pd.DataFrame(rows)
    if "adjClose" not in df.columns or "date" not in df.columns:
        return None

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    close = pd.to_numeric(df["adjClose"], errors="coerce").dropna()
    vol = pd.to_numeric(df.get("volume"), errors="coerce") if "volume" in df else None
    dollar = (close * vol).dropna() if vol is not None else pd.Series(dtype=float)
    close.name = symbol
    dollar.name = symbol
    return close, dollar


def _write(
    prefix: Path,
    closes: dict[str, pd.Series],
    vols: dict[str, pd.Series],
) -> tuple[int, int]:
    """Write the adjusted-close and dollar-volume panels to disk.

    Called both at the end and periodically mid-run as a checkpoint, so a
    2,200-request fetch that dies partway costs the tail and not the run.

    Args:
        prefix: output path prefix; two parquets are written next to it.
        closes: ticker -> dividend-adjusted close series.
        vols: ticker -> dollar-volume series.

    Returns:
        ``(n_rows, n_funds)`` of the close panel written.
    """
    prefix.parent.mkdir(parents=True, exist_ok=True)
    px = pd.DataFrame(closes).sort_index()
    px = px[~px.index.duplicated(keep="last")]
    dv = pd.DataFrame(vols).sort_index()
    dv = dv[~dv.index.duplicated(keep="last")]

    # Restrict to real market days. Unioning thousands of funds' histories
    # picks up dates that are not trading days at all: a handful of foreign or
    # thinly-traded products print on US holidays and weekends, and the union
    # keeps those rows. Every such row is NaN for ~99.9% of funds, which
    # inflates each fund's missing-value rate past the pipeline's 10% ceiling —
    # a full-panel fetch came back with 270 rows per year and every single
    # ticker was then dropped by the quality filter. Filtering on SPY restores
    # exactly 252.
    if "SPY" in px.columns:
        px, dropped = restrict_to_trading_days(px, reference="SPY")
        if dropped:
            logger.info(f"dropped {dropped} non-market rows from the close panel")
        dv = dv.reindex(px.index)
    else:
        logger.warning(
            "SPY absent from the panel — cannot establish a market calendar, so "
            "non-trading-day rows are being left in. The consumer must filter."
        )

    px.to_parquet(f"{prefix}_adjclose.parquet")
    dv.to_parquet(f"{prefix}_dollarvol.parquet")
    return px.shape


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tickers-file", required=True)
    ap.add_argument("--out-prefix", default=str(DEFAULT_PREFIX))
    args = ap.parse_args()

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    key = os.environ.get("FMP_API_KEY")
    if not key:
        logger.error("FMP_API_KEY not set")
        return 1

    tickers = sorted({t.strip() for t in Path(args.tickers_file).read_text().split() if t.strip()})
    closes: dict[str, pd.Series] = {}
    vols: dict[str, pd.Series] = {}
    failed: list[str] = []
    t0 = time.perf_counter()
    for i, sym in enumerate(tickers, 1):
        got = fetch_adj_and_volume(sym, key)
        if got is None:
            failed.append(sym)
        else:
            closes[sym], vols[sym] = got
        if i % 100 == 0 or i == len(tickers):
            logger.info(f"[{i}/{len(tickers)}] ok={len(closes)} failed={len(failed)} "
                        f"elapsed={time.perf_counter() - t0:.0f}s")
        # Checkpoint to disk so a session or network failure costs the tail
        # rather than the whole run. A full-panel fetch is ~2,200 requests.
        if i % 250 == 0 and closes:
            _write(Path(args.out_prefix), closes, vols)
            logger.info(f"checkpoint written at {i}/{len(tickers)}")
        time.sleep(_SLEEP)

    if not closes:
        logger.error("nothing fetched")
        return 1

    prefix = Path(args.out_prefix)
    n_rows, n_funds = _write(prefix, closes, vols)

    logger.info(f"wrote {n_rows} rows x {n_funds} funds -> {prefix}_adjclose.parquet")
    logger.info(f"wrote dollar volume -> {prefix}_dollarvol.parquet")
    if failed:
        logger.warning(f"failed ({len(failed)}): {', '.join(failed[:40])}")
        Path(f"{prefix}_failed.txt").write_text("\n".join(failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
