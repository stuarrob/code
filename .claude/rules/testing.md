---
paths:
  - "src/**"
  - "tests/**"
  - "scripts/**"
  - "app.py"
---
# Testing — ETFTrader

- Framework: pytest, configured in [pytest.ini](../../pytest.ini). Coverage runs HTML +
  term-missing — keep it from regressing.
- **Markers** (apply them on every new test):
  - `unit` — pure logic, no I/O
  - `integration` — multiple modules, still local
  - `slow` — long-running
  - `requires_data` — needs an external dataset
- Quick-feedback loop: `pytest -m "not slow and not requires_data"`. Run the relevant
  subset during iteration; the full non-slow suite runs at every checkpoint.
- **New code requires tests.** Bug fixes require a regression test that fails before the fix
  and passes after.
- **Mock IB.** Tests must never connect to a live broker — mock `ib_insync` clients at the
  module boundary.
- Minimum coverage targets for changes:
  - Target weights and the drift check
  - Price-load guards (missing, stale, raw basis) driven from `collect_prices`
  - Position sizing
  - Stop-loss / trailing-stop trigger conditions
  - Order construction (side, qty, type, tif, account)
