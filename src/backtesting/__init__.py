"""Transaction cost model, and the backtest harness that uses it (record 0027).

The harness lives in ``engine``, ``metrics``, ``spec`` and ``strategies``; it is run by
``scripts/run_backtest.py``.
"""

from .costs import TransactionCostModel

__all__ = ["TransactionCostModel"]
