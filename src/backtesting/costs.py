"""Transaction cost model: estimated commission, spread and slippage per trade.

Used by ``proposal.propose_trades`` to put an estimated cost on every trade in
a proposal. Defaults are about twice typical costs for liquid ETFs.
"""

import logging

logger = logging.getLogger(__name__)


class TransactionCostModel:
    """
    Model transaction costs for ETF trading.

    Typical ETF trading costs (as of 2024):
    - Commission: $0 (most brokers)
    - Bid-ask spread: 0.01% - 0.05% for liquid ETFs
    - Slippage: 0.01% - 0.10% depending on size
    - Market impact: minimal for ETFs with good liquidity

    This model uses 2x conservative estimates.
    """

    def __init__(self,
                 commission_per_trade: float = 0.0,
                 spread_bps: float = 2.0,  # 2 bps (0.02%) - already 2x typical
                 slippage_bps: float = 2.0,  # 2 bps - already 2x typical
                 min_trade_cost: float = 0.0):
        """
        Parameters
        ----------
        commission_per_trade : float
            Fixed commission per trade (default: $0, most brokers are commission-free)
        spread_bps : float
            Bid-ask spread in basis points (default: 2 bps = 0.02%)
            This is 2x typical spread for liquid ETFs
        slippage_bps : float
            Slippage in basis points (default: 2 bps = 0.02%)
            This is 2x typical slippage
        min_trade_cost : float
            Minimum cost per trade (default: $0)
        """
        self.commission = commission_per_trade
        self.spread_bps = spread_bps
        self.slippage_bps = slippage_bps
        self.min_trade_cost = min_trade_cost

        logger.info(
            f"Transaction costs: commission=${commission_per_trade:.2f}, "
            f"spread={spread_bps:.1f}bps, slippage={slippage_bps:.1f}bps"
        )

    def calculate_trade_cost(self,
                            trade_value: float,
                            is_buy: bool = True) -> float:
        """
        Calculate cost for a single trade.

        Parameters
        ----------
        trade_value : float
            Dollar value of the trade (positive)
        is_buy : bool
            True if buying, False if selling

        Returns
        -------
        float
            Total transaction cost (always positive)
        """
        if trade_value <= 0:
            return 0.0

        # Commission (fixed)
        commission_cost = self.commission

        # Spread cost (% of trade value)
        # When buying, pay the ask (higher)
        # When selling, receive the bid (lower)
        spread_cost = trade_value * (self.spread_bps / 10000.0)

        # Slippage cost (% of trade value)
        slippage_cost = trade_value * (self.slippage_bps / 10000.0)

        # Total cost
        total_cost = commission_cost + spread_cost + slippage_cost

        # Apply minimum
        total_cost = max(total_cost, self.min_trade_cost)

        return total_cost
