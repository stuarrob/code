---
paths:
  - "src/**"
  - "scripts/**"
  - "signals/**"
  - "tests/**"
  - "notebooks/**"
  - "app.py"
---
# Python — ETFTrader specifics

General Python style and quantitative correctness: `~/.claude/rules/quant-code.md`.

- **Type hints:** match the style in [src/factors/base_factor.py](../../src/factors/base_factor.py).
- **Use the project logger**, never `print`, in `src/`:
  ```python
  from src.utils.logging_config import get_logger
  logger = get_logger(__name__)
  ```
  Prints inside notebooks are fine for exploration.
- **Dataclasses for config** (see `BacktestConfig`). **ABCs for extension points**
  (see `BaseFactor` in [src/factors/base_factor.py](../../src/factors/base_factor.py)).
- **Costs and slippage** go through the cost model in [src/backtesting/](../../src/backtesting/).
  Don't recompute fees ad-hoc inside a strategy or notebook.
