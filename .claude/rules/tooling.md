---
paths:
  - "pyproject.toml"
  - "pytest.ini"
  - "environment.yml"
  - ".github/**"
  - ".pre-commit-config.yaml"
  - "ruff.toml"
  - "mypy.ini"
---
# Recommended future guardrails (not yet enforced)

These are not configured today. If the user adopts them, the rules they back should be
upgraded from "documented" to "enforced."

- **Linter / formatter:** [`ruff`](https://docs.astral.sh/ruff/) — single tool, replaces
  black + flake8 + isort. Suggested config: `select = ["E", "F", "I", "B", "UP", "SIM"]`,
  line length 100.
- **Type checker:** `mypy --strict` over `src/` (exclude the parked ideas, `src/fx_options/`
  and `src/leveraged/`).
- **Pre-commit hooks:** `ruff`, `mypy`, and `scripts/audit_claims.py --skip-data`.
- **CI:** a `.github/workflows/test.yml` that runs `pytest -m "not slow and not requires_data"`
  plus the lint and type-check steps above.

If you (Claude) are asked to "set up tooling" or "add CI", this list is the starting point.
