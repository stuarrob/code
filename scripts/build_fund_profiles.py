"""Cache each fund's own published profile from FMP ``stable/etf/info``.

Why this exists: we were inferring a fund's investment style from its returns
when the fund publishes the answer. FMP returns the issuer's own description —
"Vanguard Morningstar Growth ETF", "Schwab U.S. Dividend Equity ETF" — plus the
asset class, expense ratio, assets under management, average volume, holdings
count and inception date.

That one call feeds three things at once:

- **Value and style classification.** The label, not a regression. The cached
  fundamentals have zero coverage on P/B and P/E, so style had been coming from
  dividend yield, which is why every holding was a dividend fund.
- **Universe eligibility.** Assets, fee and volume are the screens that would
  replace the hand-written whitelist.
- **A name-based leverage check**, when one is wired in. "ProShares UltraPro"
  is a cheaper and more reliable signal than a regression on returns.

Resume-safe and checkpointed: rerun to pick up failures, and a run that dies
costs the tail rather than everything.

Feeds ``src/data_collection/universe.py`` (the rules universe): asset class,
name, expense ratio. Profiles change slowly; refresh monthly, or when the
applet reports them older than its limit.

Usage
-----
    python scripts/build_fund_profiles.py                 # full FMP universe, resume
    python scripts/build_fund_profiles.py --refresh       # refetch everything
    python scripts/build_fund_profiles.py --tickers-file LIST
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

from src.utils.logging_config import get_logger  # noqa: E402

logger = get_logger(__name__)

_BASE = "https://financialmodelingprep.com/stable/etf/info"
DEFAULT_OUT = (
    Path.home() / "trade_data" / "ETFTrader" / "processed" / "fund_profiles.parquet"
)
_SLEEP = 0.10
_CHECKPOINT_EVERY = 250

# Fields kept. `sectorsList` and `holdings` are dropped: they are nested,
# they dominate the file size, and nothing here needs them yet.
_FIELDS = (
    "symbol", "name", "description", "assetClass", "etfCompany", "domicile",
    "expenseRatio", "assetsUnderManagement", "avgVolume", "inceptionDate",
    "holdingsCount", "nav", "isActivelyTrading", "website",
)


def fetch_profile(symbol: str, api_key: str, timeout: float = 30.0) -> dict | None:
    """Fetch one fund's published profile.

    Args:
        symbol: ETF ticker.
        api_key: FMP key.
        timeout: HTTP timeout in seconds.

    Returns:
        Flat dict of the fields in ``_FIELDS``, or None on failure or if the
        symbol is unknown to FMP.
    """
    url = f"{_BASE}?symbol={urllib.parse.quote(symbol)}&apikey={api_key}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"{symbol}: {type(exc).__name__}: {exc}")
        return None
    if isinstance(payload, list):
        if not payload:
            return None
        payload = payload[0]
    if not isinstance(payload, dict):
        return None
    row = {k: payload.get(k) for k in _FIELDS}
    row["symbol"] = row.get("symbol") or symbol
    return row


def _write(out: Path, rows: list[dict]) -> int:
    """Write the profile table, newest row per symbol winning.

    Args:
        out: parquet path.
        rows: accumulated profile dicts.

    Returns:
        Number of rows written.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        return 0
    df = df.drop_duplicates(subset=["symbol"], keep="last")
    df["fetched_at"] = pd.Timestamp.now("UTC").isoformat()
    df.to_parquet(out)
    return len(df)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tickers-file", default=None,
                    help="one ticker per line; default: the full FMP universe")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--refresh", action="store_true",
                    help="refetch symbols already cached instead of skipping them")
    args = ap.parse_args()

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    key = os.environ.get("FMP_API_KEY")
    if not key:
        logger.error("FMP_API_KEY not set")
        return 1

    out = Path(args.out)
    if args.tickers_file:
        tickers = sorted({
            t.strip().upper()
            for t in Path(args.tickers_file).read_text().split() if t.strip()
        })
    else:
        from src.data_collection.fmp_prices import SCOPE_FULL, universe_tickers
        tickers = universe_tickers(SCOPE_FULL)

    rows: list[dict] = []
    have: set[str] = set()
    if out.exists() and not args.refresh:
        existing = pd.read_parquet(out)
        rows = existing.to_dict("records")
        have = set(existing["symbol"].astype(str))
        logger.info(f"resuming: {len(have)} profiles already cached")

    todo = [t for t in tickers if t not in have]
    logger.info(f"fetching {len(todo)} of {len(tickers)} profiles")

    failed: list[str] = []
    t0 = time.perf_counter()
    for i, sym in enumerate(todo, 1):
        row = fetch_profile(sym, key)
        if row is None:
            failed.append(sym)
        else:
            rows.append(row)
        if i % 100 == 0 or i == len(todo):
            logger.info(f"[{i}/{len(todo)}] ok={len(rows)} failed={len(failed)} "
                        f"elapsed={time.perf_counter() - t0:.0f}s")
        if i % _CHECKPOINT_EVERY == 0 and rows:
            _write(out, rows)
            logger.info(f"checkpoint written at {i}/{len(todo)}")
        time.sleep(_SLEEP)

    n = _write(out, rows)
    logger.info(f"wrote {n} profiles -> {out}")
    if failed:
        logger.warning(f"failed ({len(failed)}): {', '.join(failed[:40])}")
        Path(str(out) + ".failed.txt").write_text("\n".join(failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
