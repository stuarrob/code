"""Regression tests for the 2026-09-12 factor NaN defect.

Quality and volatility called ``DataFrame.dropna()`` row-wise on the return
window. On a wide panel where some ticker has no data on every row — a fund
not yet launched, or delisted — the window emptied and every score came back
NaN. The integrator then ranked the factor as a constant. On the live scoring
frame this made quality 0/644 and volatility 0/644 for the strategy's entire
life. These tests reproduce that condition and pin the fix.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.factors.quality_factor import QualityFactor
from src.factors.volatility_factor import VolatilityFactor

_N_DAYS = 300
_LOOKBACK_Q = 252
_LOOKBACK_V = 60


def _panel(seed: int = 7) -> pd.DataFrame:
    """Five random-walk price series; ticker E has no data at all in the window."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=_N_DAYS)
    px = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0004, 0.012, size=(_N_DAYS, 4)), axis=0),
        index=idx, columns=list("ABCD"),
    )
    px["E"] = np.nan          # not yet launched: NaN on every row
    return px


@pytest.mark.unit
def test_quality_scores_every_complete_column_when_one_column_is_all_nan():
    px = _panel()
    scores = QualityFactor(lookback=_LOOKBACK_Q).calculate(px)
    assert scores[list("ABCD")].notna().all(), "complete columns must score"
    assert np.isnan(scores["E"]), "a column with no data must score NaN, not a number"


@pytest.mark.unit
def test_volatility_scores_every_complete_column_when_one_column_is_all_nan():
    px = _panel()
    scores = VolatilityFactor(lookback=_LOOKBACK_V).calculate(px)
    assert scores[list("ABCD")].notna().all()
    assert np.isnan(scores["E"])


@pytest.mark.unit
def test_under_observed_column_scores_nan_not_a_number():
    px = _panel()
    # Ticker D has only 30 valid days inside a 252-day window.
    px.loc[px.index[:-30], "D"] = np.nan
    scores = QualityFactor(lookback=_LOOKBACK_Q).calculate(px)
    assert np.isnan(scores["D"])
    assert scores[list("ABC")].notna().all()


@pytest.mark.unit
def test_factor_refuses_to_return_a_mostly_nan_result():
    px = _panel()
    # Make most of the universe unscorable: only A has data.
    px[list("BCD")] = np.nan
    from src.factors.base_factor import MAX_NAN_FRACTION  # absent before the fix
    assert MAX_NAN_FRACTION < 0.8
    with pytest.raises(ValueError, match="NaN"):
        QualityFactor(lookback=_LOOKBACK_Q).calculate(px)
    with pytest.raises(ValueError, match="NaN"):
        VolatilityFactor(lookback=_LOOKBACK_V).calculate(px)
