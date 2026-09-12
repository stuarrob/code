"""
Base Factor Abstract Class

All factor implementations inherit from this class to ensure consistent interface.
"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Optional
try:
    from src.utils.logging_config import get_logger
except ModuleNotFoundError:
    import logging
    get_logger = logging.getLogger

logger = get_logger(__name__)

# A column needs at least this share of the lookback in valid returns to be
# scored; below it the factor returns NaN for that column explicitly.
MIN_OBS_FRACTION: float = 0.80
# A factor that scores fewer than this share of the universe is broken, not
# weak — validate_output raises rather than let NaN flow into the integrator.
MAX_NAN_FRACTION: float = 0.50


class BaseFactor(ABC):
    """
    Abstract base class for all factor calculations.

    All factors should:
    1. Calculate a score for each ETF
    2. Normalize scores to z-score (mean=0, std=1)
    3. Handle missing data gracefully
    4. Be deterministic and testable
    """

    def __init__(self, name: str, lookback_period: int):
        """
        Initialize factor.

        Args:
            name: Factor name (e.g., 'momentum', 'quality')
            lookback_period: Number of days of historical data needed
        """
        self.name = name
        self.lookback_period = lookback_period
        logger.debug(f"Initialized {name} factor with lookback={lookback_period}")

    @abstractmethod
    def calculate(self, prices: pd.DataFrame, **kwargs) -> pd.Series:
        """
        Calculate factor scores for each ETF.

        Args:
            prices: DataFrame with ETF prices, columns=tickers, index=dates
            **kwargs: Additional data (volumes, fundamentals, etc.)

        Returns:
            pd.Series: Factor scores, normalized to z-score
                      Index = ticker symbols
                      Values = normalized scores
        """
        pass

    def validate_data(self, prices: pd.DataFrame) -> None:
        """
        Validate that input data is sufficient for calculation.

        Raises:
            ValueError: If data is insufficient
        """
        if len(prices) < self.lookback_period:
            raise ValueError(
                f"{self.name} factor requires {self.lookback_period} days of data, "
                f"but only {len(prices)} days provided"
            )

        if prices.isnull().any().any():
            null_cols = prices.columns[prices.isnull().any()].tolist()
            logger.warning(f"{self.name}: Found NaN values in {len(null_cols)} ETFs")

    def window_returns(self, price_window: pd.DataFrame) -> pd.DataFrame:
        """Daily simple returns over the window, handled per column.

        Never drops rows. On a wide panel with staggered inceptions and
        delistings some column is NaN on every row, so a row-wise
        ``dropna()`` empties the window and every factor scores NaN — which
        the integrator then ranks as a constant. That is how quality and
        volatility were silently absent from the live strategy until
        2026-09-12. Columns with fewer than ``MIN_OBS_FRACTION`` of the
        lookback in valid returns are set to all-NaN so they score NaN
        explicitly rather than from a handful of observations.

        Args:
            price_window: prices, dates x tickers, already sliced to the
                lookback (``prices.iloc[-lookback:]``).

        Returns:
            DataFrame of returns with the first (all-NaN) row removed and
            under-observed columns masked to NaN.
        """
        returns = price_window.pct_change().iloc[1:]
        min_obs = int(MIN_OBS_FRACTION * self.lookback_period)
        under = returns.notna().sum() < min_obs
        if under.any():
            returns = returns.copy()
            returns.loc[:, under[under].index] = np.nan
        return returns

    def validate_output(self, scores: pd.Series) -> pd.Series:
        """Fail loudly if the factor scored too little of the universe.

        A factor that returns NaN for most tickers is not a weak signal, it is
        a broken one, and downstream code replaces NaN with a constant rank
        without complaint. Raise instead.

        Args:
            scores: the factor's output, index = tickers.

        Returns:
            ``scores`` unchanged, for call-site convenience.

        Raises:
            ValueError: if more than ``MAX_NAN_FRACTION`` of scores are NaN.
        """
        if len(scores) == 0:
            raise ValueError(f"{self.name}: factor returned no scores")
        nan_frac = float(scores.isna().mean())
        if nan_frac > MAX_NAN_FRACTION:
            raise ValueError(
                f"{self.name}: {nan_frac:.0%} of scores are NaN "
                f"(limit {MAX_NAN_FRACTION:.0%}) — factor is broken, refusing to continue"
            )
        return scores

    def normalize(self, scores: pd.Series, method: str = 'zscore') -> pd.Series:
        """
        Normalize scores to standard distribution.

        Args:
            scores: Raw factor scores
            method: Normalization method ('zscore', 'rank', 'minmax')

        Returns:
            pd.Series: Normalized scores
        """
        # Remove NaN values
        valid_scores = scores.dropna()

        if len(valid_scores) == 0:
            logger.error(f"{self.name}: All scores are NaN!")
            return scores

        if method == 'zscore':
            # Z-score: (x - mean) / std
            mean = valid_scores.mean()
            std = valid_scores.std()

            if std == 0:
                logger.warning(f"{self.name}: Zero std deviation, returning zeros")
                return pd.Series(0, index=scores.index)

            normalized = (scores - mean) / std

        elif method == 'rank':
            # Rank percentile (0-1)
            normalized = scores.rank(pct=True)

        elif method == 'minmax':
            # Min-max scaling (0-1)
            min_val = valid_scores.min()
            max_val = valid_scores.max()

            if max_val == min_val:
                logger.warning(f"{self.name}: All values identical, returning 0.5")
                return pd.Series(0.5, index=scores.index)

            normalized = (scores - min_val) / (max_val - min_val)

        else:
            raise ValueError(f"Unknown normalization method: {method}")

        return normalized

    def winsorize(self, scores: pd.Series, lower: float = 0.01,
                  upper: float = 0.99) -> pd.Series:
        """
        Winsorize scores to remove extreme outliers.

        Args:
            scores: Input scores
            lower: Lower percentile to clip (default 1%)
            upper: Upper percentile to clip (default 99%)

        Returns:
            pd.Series: Winsorized scores
        """
        valid_scores = scores.dropna()

        if len(valid_scores) == 0:
            return scores

        lower_bound = valid_scores.quantile(lower)
        upper_bound = valid_scores.quantile(upper)

        winsorized = scores.clip(lower=lower_bound, upper=upper_bound)

        num_clipped = ((scores < lower_bound) | (scores > upper_bound)).sum()
        if num_clipped > 0:
            logger.debug(f"{self.name}: Winsorized {num_clipped} outliers")

        return winsorized

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', lookback={self.lookback_period})"
