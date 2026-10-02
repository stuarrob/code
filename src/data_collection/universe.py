"""Rules-based ETF universe: screens instead of the hand-written list.

Shipped 2026-09-15 from research phase 1–3 (provenance:
``~/trade_data/ETFTrader/research/2026-09-15_phase1/NOTES.md``). On the same
strategy, the rules universe earned 10.0%/yr against 8.1% for the curated list
over 2011–2026 (pre-flight G1–G4 passed), matching ACWI.

A fund is eligible on a date if, on that date, it has:

  1. history     at least ``min_history_days`` trading days of adjusted closes;
  2. alive       a print within the last ``max_stale_days`` trading days;
  3. equity      an FMP asset-class label in :data:`EQUITY_LABELS`;
  4. unlevered   no leverage or inverse signal — name pattern, FMP label, or the
                 regression detector on the trailing 252 days;
  5. liquid      a 63-day median dollar volume of at least ``min_dollar_volume``;
  6. cheap       an expense ratio below ``max_expense_ratio``.

Everything is evaluated as of the date given, so the backtest and the live
applet share one function. Volatility is deliberately NOT a screen (operator
decision 2026-09-15); the strategy's own factors handle it.

Leverage detection: FMP's ``assetClass`` label misses TQQQ and every Direxion
single-stock 2x fund, so the label alone is not usable. The regression detector
finds the mechanical multiple: a high |beta| on the best-fitting candidate
underlying with the near-perfect R² only a multiple produces, or a materially
negative beta. On a known set it catches 39 of 40 levered funds with 0 false
positives across 50 ordinary ones; the miss (SVXY) is caught by name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_PROFILES_PATH = (
    Path.home() / "trade_data" / "ETFTrader" / "processed" / "fund_profiles.parquet"
)

# FMP asset-class labels that mean an equity fund. Everything else (bonds,
# commodities, alternatives, multi-asset, blank) is out of mandate.
EQUITY_LABELS = frozenset({
    "Equity", "US Equity", "International Equity", "Sector Equity",
    "Large Cap Equity", "Emerging Markets Equity", "Equity Income",
    "Global Equity", "Small/Micro Cap Equity", "Mid Cap Equity", "Growth",
    "Value", "Real Estate (Listed/REITs)", "Dividend", "Developed Markets Equity",
})
LEVERAGED_LABEL = "Leveraged/Inverse"

# Issuer-qualified where a bare word is ambiguous: "Ultra Dividend", "Ultra
# Buffer" and "Daily Income" are ordinary funds; "ProShares Ultra", "UltraShort"
# and "Direxion Daily ... Bull 2X" are not.
LEVERAGE_NAME_PATTERNS = re.compile(
    r"(\b[123](\.5)?x\b|-[123]x\b|\b(bull|bear)\b|\binverse\b|\bleverage(d)?\b"
    r"|ultrashort|ultrapro|proshares ultra|proshares short|direxion daily"
    r"|\bdaily\b.*\b(long|short)\b|\bshort\b.*\b(s&p|nasdaq|qqq|dow|russell|msci|treasury|vix)\b)",
    re.IGNORECASE,
)

# Broad, sector, country, bond and commodity funds that levered products track.
CANDIDATE_UNDERLYINGS: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "DIA", "MDY", "EFA", "EEM", "VXUS",
    "TLT", "IEF", "SHY", "HYG", "LQD", "TIP",
    "GLD", "SLV", "USO", "UNG", "DBC",
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLU", "XLP", "XLY", "XLB", "XLRE", "XLC",
    "XBI", "SOXX", "SMH", "KRE", "XOP", "GDX", "IYR", "VNQ", "ITB", "XHB", "XRT",
    "EWJ", "FXI", "EWZ", "EWY", "EWT", "INDA", "EWG", "EWU", "EWC", "EWA",
    "ARKK", "IBB", "KWEB", "TAN", "URA", "XME", "OIH", "JETS",
)
DETECTOR_WINDOW = 252
DETECTOR_MIN_OBS = 120
# A multiple shows as R² this high (2x funds sit near 0.98); ordinary funds
# tracking the same market sit lower (EWY on EEM: 0.85; a focused EM fund: 0.91).
DETECTOR_MIN_R2 = 0.90
# 2x funds sit near 2 and a decaying 3x stays above this; the rare 1.5x products
# are caught by name.
DETECTOR_LEVERED_BETA = 1.8
# -1x sits near -1.
DETECTOR_INVERSE_BETA = -0.7
DOLLAR_VOLUME_WINDOW = 63


@dataclass(frozen=True)
class UniverseSelection:
    """The eligible universe on one date, and why the rest were excluded.

    Attributes:
        asof: the date the screens were evaluated on.
        tickers: eligible funds, sorted.
        excluded: ticker -> comma-separated reasons, for every ineligible fund
            that had a price on ``asof``.
        counts: funds surviving each screen in order, for the applet's funnel.
    """

    asof: pd.Timestamp
    tickers: tuple[str, ...]
    excluded: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)


def load_profiles(path: Path = DEFAULT_PROFILES_PATH) -> pd.DataFrame:
    """Fund profiles from FMP ``stable/etf/info`` as built by ``scripts/build_fund_profiles.py``.

    Returns:
        DataFrame indexed by ticker with ``name``, ``asset_class``,
        ``expense_ratio`` (decimal: 0.0009 for 9 bps — FMP publishes percent),
        ``aum`` and ``fetched_at``.

    Raises:
        FileNotFoundError: if no profile file exists.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No fund profiles at {path}. Run scripts/build_fund_profiles.py first."
        )
    raw = pd.read_parquet(path).drop_duplicates("symbol").set_index("symbol")
    return pd.DataFrame({
        "name": raw["name"].fillna(""),
        "asset_class": raw["assetClass"].fillna(""),
        "expense_ratio": pd.to_numeric(raw["expenseRatio"], errors="coerce") / 100.0,
        "aum": pd.to_numeric(raw["assetsUnderManagement"], errors="coerce"),
        "fetched_at": raw.get("fetched_at"),
    })


def regression_leverage_flags(prices: pd.DataFrame, asof: Optional[pd.Timestamp] = None) -> pd.Series:
    """Flag funds whose trailing returns are a mechanical multiple of a candidate.

    Single-regressor R² is the squared correlation, so one correlation matrix
    covers the whole panel against every candidate at once.

    Args:
        prices: wide adjusted-close panel, dates x tickers.
        asof: last day of the window; defaults to the panel end.

    Returns:
        Boolean Series indexed like ``prices.columns``.
    """
    px = prices if asof is None else prices.loc[:asof]
    w = px.iloc[-(DETECTOR_WINDOW + 1):].pct_change(fill_method=None).iloc[1:]
    cands = [c for c in CANDIDATE_UNDERLYINGS if c in w.columns]
    if not cands:
        return pd.Series(False, index=prices.columns)
    ok = (w.notna().sum() >= DETECTOR_MIN_OBS).to_numpy()
    wz = w.fillna(0.0)
    y = wz.to_numpy(); x = wz[cands].to_numpy()
    y = y - y.mean(0); x = x - x.mean(0)
    sy = np.sqrt((y ** 2).sum(0)); sx = np.sqrt((x ** 2).sum(0))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = (y.T @ x) / np.outer(sy, sx)
        beta = (y.T @ x) / (sx ** 2)
    r2 = np.nan_to_num(corr ** 2, nan=-1.0)
    best = r2.argmax(axis=1)
    rows = np.arange(len(best))
    r2b, bb = r2[rows, best], beta[rows, best]
    flag = (r2b >= DETECTOR_MIN_R2) & ((bb >= DETECTOR_LEVERED_BETA) | (bb <= DETECTOR_INVERSE_BETA))
    return pd.Series(flag & ok, index=prices.columns)


def select_universe(
    prices: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    profiles: pd.DataFrame,
    asof: Optional[pd.Timestamp] = None,
    min_history_days: int = 252,
    max_stale_days: int = 7,
    min_dollar_volume: float = 1_000_000.0,
    max_expense_ratio: float = 0.0075,
) -> UniverseSelection:
    """Apply the six screens as of ``asof``.

    Args:
        prices: wide adjusted-close panel, dates x tickers.
        dollar_volume: wide panel of adjusted close x volume, same calendar.
        profiles: from :func:`load_profiles`.
        asof: evaluation date; defaults to the last date in ``prices``.
        min_history_days: screen 1.
        max_stale_days: screen 2, in trading days.
        min_dollar_volume: screen 5, USD per day (63-day median).
        max_expense_ratio: screen 6, decimal.

    Returns:
        :class:`UniverseSelection`.
    """
    asof = pd.Timestamp(prices.index[-1] if asof is None else asof)
    px = prices.loc[:asof]
    tickers = px.columns
    pos = len(px) - 1

    priced = px.iloc[-1].notna() | px.iloc[max(pos - max_stale_days + 1, 0):].notna().any()
    history = px.notna().sum() >= min_history_days
    alive = px.iloc[max(pos - max_stale_days + 1, 0):].notna().any()
    prof = profiles.reindex(tickers)
    profiled = pd.Series(tickers.isin(profiles.index), index=tickers)
    equity = prof["asset_class"].isin(EQUITY_LABELS)
    lev_name = prof["name"].fillna("").map(lambda s: bool(LEVERAGE_NAME_PATTERNS.search(s)))
    lev_label = prof["asset_class"].eq(LEVERAGED_LABEL)
    lev_reg = regression_leverage_flags(px)
    dv = dollar_volume.reindex(px.index).loc[:asof]
    liquid = dv.iloc[-DOLLAR_VOLUME_WINDOW:].median() >= min_dollar_volume
    liquid = liquid.reindex(tickers).fillna(False)
    cheap = prof["expense_ratio"] < max_expense_ratio

    stages = [
        ("history", history), ("alive", alive), ("profiled", profiled),
        ("equity", equity), ("unlevered", ~(lev_name | lev_label | lev_reg)),
        ("liquid", liquid), ("cheap", cheap),
    ]
    keep = pd.Series(True, index=tickers)
    counts = {"priced": int(priced.sum())}
    for name, screen in stages:
        keep &= screen.fillna(False)
        counts[name] = int(keep.sum())

    excluded: dict[str, str] = {}
    for t in tickers[~keep & priced]:
        reasons = []
        if not history[t]: reasons.append("history")
        if not alive[t]: reasons.append("stale")
        if not profiled[t]: reasons.append("no profile")
        elif not equity[t]: reasons.append(f"class={prof.at[t, 'asset_class'] or 'blank'}")
        if lev_name[t]: reasons.append("levered (name)")
        if lev_label[t]: reasons.append("levered (label)")
        if lev_reg[t]: reasons.append("levered (regression)")
        if not liquid[t]: reasons.append("illiquid")
        if profiled[t] and not cheap[t]: reasons.append("fee")
        excluded[t] = ", ".join(reasons) or "unknown"

    logger.info("Universe %s: %s", asof.date(), counts)
    return UniverseSelection(asof=asof, tickers=tuple(sorted(tickers[keep])),
                             excluded=excluded, counts=counts)
