"""Regression tests for the 2026-09-12 universe defects.

The backtest and the live universe held UBR (a 2x fund the leveraged
enumeration missed), GBTC (a Bitcoin trust on the curated list), and RSPI /
GMM (delisted funds whose cached prints decayed to pennies and were then
ranked top-30 on momentum). These pin the three screens that now catch each.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_collection.etf_filters import filter_universe, is_leveraged_etf
from src.data_collection.series_hygiene import (
    NOISE_ABS_RETURN,
    NOISE_MAX_DAYS,
    drop_unhealthy_series,
    flag_unhealthy_series,
)


@pytest.mark.unit
@pytest.mark.parametrize("ticker", ["UBR", "ROM", "QLD", "UWM", "UBT", "SPXL", "SQQQ"])
def test_missed_leveraged_tickers_are_now_recognised(ticker):
    assert is_leveraged_etf(ticker)


@pytest.mark.unit
def test_crypto_trusts_are_out_of_mandate_even_when_curated():
    kept = filter_universe(["GBTC", "BITO", "SPY"], use_curated=False)
    assert "GBTC" not in kept and "BITO" not in kept
    assert "SPY" in kept


def _healthy(n: int = 400, seed: int = 3) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.cumprod(1 + rng.normal(0.0003, 0.01, n)),
                     index=pd.bdate_range("2024-01-01", periods=n))


@pytest.mark.unit
def test_hygiene_screen_flags_stub_frozen_and_noise_but_not_healthy():
    good = _healthy()
    stub = good.copy(); stub.iloc[-100:] = stub.max() * 0.001          # decayed to pennies
    frozen = good.copy(); frozen.iloc[-90:] = frozen.iloc[-91]          # stopped printing
    rng = np.random.default_rng(9)
    noise = good.copy()
    spikes = rng.choice(np.arange(50, 380), size=NOISE_MAX_DAYS + 3, replace=False)
    noise.iloc[spikes] *= 1.6                                           # repeated fake jumps
    px = pd.DataFrame({"GOOD": good, "STUB": stub, "FROZEN": frozen, "NOISE": noise})

    flags = flag_unhealthy_series(px)
    assert "GOOD" not in flags
    assert "stub" in flags["STUB"]
    assert "frozen" in flags["FROZEN"]
    assert "noise" in flags["NOISE"]

    kept, dropped = drop_unhealthy_series(px)
    assert list(kept.columns) == ["GOOD"]
    assert set(dropped) == {"STUB", "FROZEN", "NOISE"}


@pytest.mark.unit
def test_hygiene_screen_ignores_pre_inception_nan():
    good = _healthy()
    late = good.copy(); late.iloc[:200] = np.nan                        # launched mid-sample
    px = pd.DataFrame({"GOOD": good, "LATE": late})
    assert flag_unhealthy_series(px) == {}


@pytest.mark.unit
def test_delisted_series_is_stale_live_but_kept_in_backtest():
    good = _healthy()
    dead = good.copy(); dead.iloc[-120:] = np.nan                       # no print for 120 rows
    px = pd.DataFrame({"GOOD": good, "DEAD": dead})
    assert flag_unhealthy_series(px, drop_stale=False) == {}            # point-in-time: alive earlier
    live = flag_unhealthy_series(px, drop_stale=True)
    assert "stale" in live["DEAD"] and "GOOD" not in live


# ────────────────────────────────────────────────────────────────
# Unadjusted share splits. Added 2026-09-12: the live matrix is built from FMP
# `historical-price-eod/full`, which is RAW, so on 2026-04-17 it reports VGT at
# -87.3% and VUG at -83.1%. Those are forward splits, never adjusted. VGT's
# true twelve-month return was +22.2% while the panel said -84.5%, which ranked
# the Vanguard technology fund in the 0.6th percentile of momentum.
#
# A split is ONE observation, so the count-based noise screen is blind to it.
# ────────────────────────────────────────────────────────────────

@pytest.mark.unit
def test_single_unadjusted_split_is_flagged():
    idx = pd.bdate_range(end=pd.Timestamp("2026-09-11"), periods=400)
    rng = np.random.default_rng(5)
    good = 100 * np.cumprod(1 + rng.normal(0.0004, 0.009, len(idx)))
    split = good.copy()
    split[250:] = split[250:] / 8.0          # an 8:1 forward split, unadjusted
    px = pd.DataFrame({"CLEAN": good, "VGTLIKE": split}, index=idx)
    flags = flag_unhealthy_series(px)
    assert "VGTLIKE" in flags
    assert "split" in flags["VGTLIKE"]
    assert "CLEAN" not in flags


@pytest.mark.unit
def test_noise_screen_alone_does_not_catch_a_split():
    """Pin the gap this screen closes: one big day is not 'noise'."""
    idx = pd.bdate_range(end=pd.Timestamp("2026-09-11"), periods=400)
    rng = np.random.default_rng(6)
    px = 100 * np.cumprod(1 + rng.normal(0.0004, 0.009, len(idx)))
    px[250:] = px[250:] / 8.0
    frame = pd.DataFrame({"VGTLIKE": px}, index=idx)
    rets = frame.pct_change()
    n_big = int((rets["VGTLIKE"].abs() > NOISE_ABS_RETURN).sum())
    assert n_big <= NOISE_MAX_DAYS, "a split is a single day, so noise cannot see it"
    assert "split" in flag_unhealthy_series(frame)["VGTLIKE"]


@pytest.mark.unit
def test_ordinary_crash_is_not_called_a_split():
    """March 2020 was about -12% in a day. That must stay in the universe."""
    idx = pd.bdate_range(end=pd.Timestamp("2026-09-11"), periods=400)
    rng = np.random.default_rng(7)
    px = 100 * np.cumprod(1 + rng.normal(0.0004, 0.009, len(idx)))
    px[250:] = px[250:] * 0.88               # a -12% gap down
    frame = pd.DataFrame({"CRASH": px}, index=idx)
    flags = flag_unhealthy_series(frame)
    assert "split" not in flags.get("CRASH", "")
