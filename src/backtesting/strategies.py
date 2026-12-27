"""Strategies the backtest harness can run (record 0027).

A strategy maps a decision date and the prices known on that date to target
weights. The engine passes only ``prices.loc[:date]``, so a strategy cannot see
the future. Fixed weights are the only strategy so far; rotation and long-short
arrive as new functions with the test that needs them (records 0024, 0026).
"""

from __future__ import annotations

from typing import Callable, Mapping

import pandas as pd

# (decision date, prices up to and including that date) -> weights by fund name.
Strategy = Callable[[pd.Timestamp, pd.DataFrame], pd.Series]


def fixed_weights(weights: Mapping[str, float]) -> Strategy:
    """A strategy that holds the same weights at every decision.

    Args:
        weights: fund name -> weight, long-only, summing to at most 1. Any
            remainder is held as cash by the engine.

    Returns:
        A :data:`Strategy` that ignores prices.
    """
    target = pd.Series(dict(weights), dtype=float)

    def strategy(date: pd.Timestamp, prices: pd.DataFrame) -> pd.Series:
        return target.copy()

    return strategy
