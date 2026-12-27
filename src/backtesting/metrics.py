"""Performance statistics and inference for backtest returns (record 0027).

All inputs are simple daily returns (fractions) on the same calendar. Annual
figures use :data:`ANN` sessions a year. Formulas match the 2026-12-27 panel
research (``factor_test.py``), so its numbers can be reproduced.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252
BOOT_DRAWS = 2000
BOOT_BLOCK = 63          # about one quarter of sessions
BOOT_SEED = 7
ROLLING_MONTHS = 36


def _cagr(returns: pd.Series) -> float:
    nav = (1.0 + returns).prod()
    return nav ** (ANN / len(returns)) - 1.0


def performance(returns: pd.Series, benchmark: pd.Series, rf: pd.Series) -> dict[str, float]:
    """Headline statistics of one return series against a benchmark.

    Args:
        returns: daily returns of the strategy.
        benchmark: daily returns of the benchmark; aligned to ``returns``.
        rf: daily risk-free returns; aligned to ``returns``.

    Returns:
        CAGR %, active CAGR in pp, vol %, Sharpe, Sortino, max drawdown %,
        tracking error %, information ratio and beta.
    """
    s = returns.dropna()
    b = benchmark.reindex(s.index)
    ex = s - rf.reindex(s.index)
    active = s - b
    nav = (1.0 + s).cumprod()
    downside = np.sqrt((np.minimum(ex, 0.0) ** 2).mean())
    te = active.std()
    return {
        "CAGR %": 100 * _cagr(s),
        "vs bench pp": 100 * (_cagr(s) - _cagr(b)),
        "Vol %": 100 * s.std() * np.sqrt(ANN),
        "Sharpe": ex.mean() / ex.std() * np.sqrt(ANN),
        "Sortino": ex.mean() * ANN / (downside * np.sqrt(ANN)),
        "MaxDD %": 100 * (nav / nav.cummax() - 1.0).min(),
        "TE %": 100 * te * np.sqrt(ANN),
        "IR": active.mean() / te * np.sqrt(ANN) if te > 0 else np.nan,
        "beta": np.cov(s, b)[0, 1] / b.var(),
    }


def block_bootstrap(returns: pd.Series, benchmark: pd.Series, rf: pd.Series,
                    draws: int = BOOT_DRAWS, block: int = BOOT_BLOCK,
                    seed: int = BOOT_SEED) -> tuple[float, float]:
    """Circular block bootstrap of the strategy's edge over a benchmark.

    Days are resampled in blocks, the same days for strategy, benchmark and
    risk-free rate, so their correlation is kept.

    Returns:
        ``(P(active return <= 0) %, P(Sharpe difference <= 0) %)``. Near 50%
        means no evidence of an edge.
    """
    rng = np.random.default_rng(seed)
    x = np.c_[returns.to_numpy(), benchmark.reindex(returns.index).to_numpy(),
              rf.reindex(returns.index).to_numpy()]
    n = len(x)
    active, sharpe_diff = np.empty(draws), np.empty(draws)
    for i in range(draws):
        starts = rng.integers(0, n, n // block + 1)
        ix = np.concatenate([np.arange(a, a + block) % n for a in starts])[:n]
        y = x[ix]
        e1, e2 = y[:, 0] - y[:, 2], y[:, 1] - y[:, 2]
        active[i] = (y[:, 0] - y[:, 1]).mean() * ANN
        sharpe_diff[i] = (e1.mean() / e1.std() - e2.mean() / e2.std()) * np.sqrt(ANN)
    return 100 * float((active <= 0).mean()), 100 * float((sharpe_diff <= 0).mean())


def rolling_win_share(returns: pd.Series, benchmark: pd.Series,
                      months: int = ROLLING_MONTHS) -> float:
    """Share (%) of rolling ``months`` windows, month-end to month-end, the strategy wins."""
    navs = (1.0 + pd.DataFrame({"s": returns, "b": benchmark.reindex(returns.index)})).cumprod()
    windows = navs.resample("ME").last().pct_change(months).dropna()
    return 100 * float((windows["s"] > windows["b"]).mean())
