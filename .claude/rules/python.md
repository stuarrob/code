---
paths:
  - "src/**"
  - "scripts/**"
  - "tests/**"
  - "app.py"
---
# Python — ETFTrader specifics

General Python style and quantitative correctness: `~/.claude/rules/quant-code.md`.

- **Type hints:** match the style in [src/portfolio/strategy.py](../../src/portfolio/strategy.py).
- **Use the project logger**, never `print`, in `src/`:
  ```python
  from src.utils.logging_config import get_logger
  logger = get_logger(__name__)
  ```
  Prints inside notebooks are fine for exploration.
- **Frozen dataclasses for config and results** (see `SmartBetaPolicy` in
  [src/portfolio/policy.py](../../src/portfolio/policy.py) and `DriftCheck`).
- **Costs and slippage** go through the cost model in [src/backtesting/](../../src/backtesting/).
  Don't recompute fees ad-hoc inside a strategy or notebook.
