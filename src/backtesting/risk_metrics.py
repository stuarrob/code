"""Correct, shared risk metrics. One definition, used by research and reporting.

Written 2026-09-12 after two defects were found in the metrics the strategy was
being judged on:

1. **Inconsistent risk-free treatment.** The diagnostics subtracted a hardcoded
   flat 4%/yr from the strategy's returns but benchmark figures were quoted raw.
   The penalty scales as rf/sigma, so at 12% strategy volatility it cost 0.33 of
   Sharpe against 0.23 at SPY's 17% — an artificial 0.10 handicap, on top of the
   4% itself being wrong (the actual T-bill averaged far less over 2011--2026).
   Every function here takes an explicit ``rf_daily`` series and applies it
   identically to whatever it is given.

2. **Mis-specified downside deviation.** Both the diagnostics and
   ``metrics.PerformanceMetrics.sortino_ratio`` computed
   ``returns[returns < 0].std()`` — the standard deviation *about the mean of the
   negative returns*, which is not downside deviation and is systematically too
   small. The correct quantity is the root-mean-square shortfall below the
   target, counting non-shortfall periods as zero:
   :math:`\\sigma_D = \\sqrt{\\frac{1}{T}\\sum_t \\min(r_t - \\tau, 0)^2}`.

All functions take simple (not log) daily returns and annualise with 252.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import pandas as pd

TRADING_DAYS: int = 252

RfLike = Union[float, pd.Series, None]


def _rf_series(returns: pd.Series, rf: RfLike) -> pd.Series:
    """Coerce a risk-free input to a daily series aligned to ``returns``.

    Args:
        returns: daily simple returns.
        rf: annual rate as a float, a *daily* rate series, or None for zero.

    Returns:
        Daily risk-free series on ``returns.index``, missing values filled 0.
    """
    if rf is None:
        return pd.Series(0.0, index=returns.index)
    if isinstance(rf, (int, float)):
        return pd.Series(float(rf) / TRADING_DAYS, index=returns.index)
    return rf.reindex(returns.index).ffill().fillna(0.0)


def excess_returns(returns: pd.Series, rf: RfLike) -> pd.Series:
    """Daily returns net of the daily risk-free rate."""
    r = returns.dropna()
    return r - _rf_series(r, rf)


def cagr(returns: pd.Series) -> float:
    """Geometric annual growth rate implied by the compounded return series."""
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    total = float((1.0 + r).prod())
    if total <= 0:
        return -1.0
    return total ** (TRADING_DAYS / len(r)) - 1.0


def volatility(returns: pd.Series) -> float:
    """Annualised standard deviation of daily returns."""
    r = returns.dropna()
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(r) > 1 else float("nan")


def sharpe(returns: pd.Series, rf: RfLike = None) -> float:
    """Annualised Sharpe ratio: mean excess return over its own volatility.

    Args:
        returns: daily simple returns.
        rf: annual float, daily series, or None (zero). MUST be the same for
            every series being compared.
    """
    e = excess_returns(returns, rf)
    if len(e) < 2 or e.std(ddof=1) == 0:
        return float("nan")
    return float(e.mean() / e.std(ddof=1) * np.sqrt(TRADING_DAYS))


def downside_deviation(returns: pd.Series, rf: RfLike = None) -> float:
    """Annualised root-mean-square shortfall below the target return.

    Periods above the target contribute zero, and the denominator is the full
    sample length — not the count of shortfall periods. This is the definition
    Sortino intended; taking ``std()`` of only the negative observations gives a
    different and smaller number.
    """
    e = excess_returns(returns, rf)
    if len(e) < 2:
        return float("nan")
    shortfall = np.minimum(e.to_numpy(), 0.0)
    return float(np.sqrt(np.mean(shortfall ** 2)) * np.sqrt(TRADING_DAYS))


def sortino(returns: pd.Series, rf: RfLike = None) -> float:
    """Annualised Sortino ratio: mean excess return over downside deviation."""
    e = excess_returns(returns, rf)
    dd = downside_deviation(returns, rf)
    if not np.isfinite(dd) or dd == 0:
        return float("nan")
    return float(e.mean() * TRADING_DAYS / dd)


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough fractional decline of the compounded series."""
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    eq = (1.0 + r).cumprod()
    return float((eq / eq.cummax() - 1.0).min())


def calmar(returns: pd.Series) -> float:
    """CAGR divided by the absolute worst drawdown."""
    dd = max_drawdown(returns)
    return float("nan") if not np.isfinite(dd) or dd == 0 else cagr(returns) / abs(dd)


@dataclass(frozen=True)
class CapmResult:
    """CAPM regression of excess strategy returns on excess market returns.

    Attributes:
        alpha_annual: intercept, annualised by multiplying by 252.
        alpha_t: Newey-West t-statistic on the intercept.
        beta: slope against the market.
        beta_t: Newey-West t-statistic on the slope.
        r_squared: fraction of variance explained.
        n_obs: observations used.
        nw_lags: Newey-West lag truncation actually applied.
    """

    alpha_annual: float
    alpha_t: float
    beta: float
    beta_t: float
    r_squared: float
    n_obs: int
    nw_lags: int


def capm(
    returns: pd.Series,
    market: pd.Series,
    rf: RfLike = None,
    nw_lags: Optional[int] = None,
) -> CapmResult:
    """Regress excess returns on excess market returns with HAC standard errors.

    This is the test of whether a strategy adds value *above its market
    exposure*: a positive, statistically significant ``alpha_annual`` is the
    claim smart-beta factor investing makes. Comparing raw Sharpe ratios does
    not answer it, because a portfolio can have a lower Sharpe than the index
    and still carry positive alpha (or the reverse) once beta differs from one.

    Standard errors use the Newey-West HAC estimator, because daily portfolio
    returns are autocorrelated and OLS errors would overstate significance.
    Default lag truncation is the usual :math:`\\lfloor 4(T/100)^{2/9} \\rfloor`.

    Args:
        returns: strategy daily simple returns.
        market: benchmark daily simple returns.
        rf: annual float, daily series, or None. Applied to both sides.
        nw_lags: override the automatic HAC lag truncation.

    Returns:
        :class:`CapmResult`.
    """
    df = pd.concat([returns.rename("r"), market.rename("m")], axis=1).dropna()
    if len(df) < 30:
        return CapmResult(*( [float("nan")] * 5 + [len(df), 0] ))
    rf_d = _rf_series(df["r"], rf)
    y = (df["r"] - rf_d).to_numpy()
    x = (df["m"] - rf_d).to_numpy()
    n = len(y)

    X = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    coef = xtx_inv @ (X.T @ y)
    resid = y - X @ coef

    lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))) if nw_lags is None else nw_lags
    lags = max(0, min(lags, n - 2))

    # Newey-West: S = sum_{l=-L}^{L} w_l * sum_t u_t u_{t-l} x_t x_{t-l}'
    s = (resid[:, None] * X).T @ (resid[:, None] * X)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        a = (resid[lag:, None] * X[lag:])
        b = (resid[:-lag, None] * X[:-lag])
        g = a.T @ b
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.diag(cov))

    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return CapmResult(
        alpha_annual=float(coef[0] * TRADING_DAYS),
        alpha_t=float(coef[0] / se[0]) if se[0] > 0 else float("nan"),
        beta=float(coef[1]),
        beta_t=float(coef[1] / se[1]) if se[1] > 0 else float("nan"),
        r_squared=1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        n_obs=n,
        nw_lags=lags,
    )


def information_ratio(returns: pd.Series, benchmark: pd.Series) -> float:
    """Annualised active return divided by annualised tracking error."""
    df = pd.concat([returns.rename("r"), benchmark.rename("b")], axis=1).dropna()
    active = df["r"] - df["b"]
    if len(active) < 2 or active.std(ddof=1) == 0:
        return float("nan")
    return float(active.mean() / active.std(ddof=1) * np.sqrt(TRADING_DAYS))


def scale_to_volatility(returns: pd.Series, target_vol: float) -> pd.Series:
    """Lever or de-lever a return series to a target annualised volatility.

    Used for volatility-matched comparison: a strategy with a higher Sharpe but
    lower volatility than the index should be compared at equal risk, since the
    investor can always scale exposure. Scaling is a single constant applied
    over the whole sample (no look-ahead within the period is avoided by this —
    it is a descriptive comparison, not a tradeable strategy).

    Args:
        returns: daily simple returns.
        target_vol: desired annualised volatility, e.g. 0.171.

    Returns:
        Scaled daily return series.
    """
    v = volatility(returns)
    if not np.isfinite(v) or v == 0:
        return returns
    return returns * (target_vol / v)


@dataclass(frozen=True)
class Summary:
    """Standard metric set computed on one consistent risk-free basis."""

    cagr: float
    vol: float
    sharpe: float
    sortino: float
    max_dd: float
    calmar: float
    n_obs: int


def summarise(returns: pd.Series, rf: RfLike = None) -> Summary:
    """Compute the standard metric set for one return series."""
    r = returns.dropna()
    return Summary(
        cagr=cagr(r), vol=volatility(r), sharpe=sharpe(r, rf), sortino=sortino(r, rf),
        max_dd=max_drawdown(r), calmar=calmar(r), n_obs=len(r),
    )
