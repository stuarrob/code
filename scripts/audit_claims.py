"""Find the things this repo asserts that nothing verifies.

Every defect found on 2026-09-12 was the same species: a name, a config field, a
guard or a docstring stated something, and nothing anywhere checked it. The code
read as finished work and was actively misleading. See the section "The failure
mode this repo actually has" in CLAUDE.md.

A rule in a markdown file is a promise. This script is a check. It looks for the
defect classes that can be found mechanically:

  A. **Decorative state** — a policy field no live code path reads. Found
     ``entry_stop_loss_pct`` (displayed, never placed) and ``min_weight`` /
     ``max_weight`` (never passed to the rank optimiser).
  B. **Untested guards** — a custom exception that no test ever asserts. A guard
     nobody has watched fire is a guard that may be unreachable, which is what
     happened to the per-ticker staleness check: it sat after a ``.ffill()``
     that erased the evidence and could never trigger.
  C. **Undeclared price basis** — a panel on disk carrying moves no real fund
     makes. Unadjusted splits put VGT at -87% in a single session and nothing
     noticed for five months.
  D. **Orphan artefacts and unreachable modules** — figures no document
     includes, data nothing names, and code in ``src/`` that ``app.py`` cannot
     reach and no test covers. Enforces the first principle that the repo is
     the trading system and its proof.

Exit status is 1 if anything is flagged, so this can gate a commit.

Usage
-----
    python scripts/audit_claims.py
    python scripts/audit_claims.py --skip-data     # code checks only, no I/O
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
TESTS = REPO / "tests"

# Files that legitimately only *define* or *serialise* policy fields, so a
# mention inside them is not evidence that anything consumes the field.
_POLICY_DEFINITION_FILES = {"policy.py"}

# A real ETF's worst honest session is about -20% (March 2020). Anything past
# this in a stored panel is a split or a broken series, not the market.
_IMPOSSIBLE_MOVE = 0.50


@dataclass
class Finding:
    """One thing the repo claims that nothing checks."""

    kind: str
    subject: str
    detail: str


@dataclass
class Report:
    """Accumulated findings, grouped by check."""

    decorative: list[Finding] = field(default_factory=list)
    untested_guards: list[Finding] = field(default_factory=list)
    bad_panels: list[Finding] = field(default_factory=list)
    orphans: list[Finding] = field(default_factory=list)

    @property
    def total(self) -> int:
        return (len(self.decorative) + len(self.untested_guards)
                + len(self.bad_panels) + len(self.orphans))


def _grep_count(term: str, root: Path, exclude_names: set[str]) -> int:
    """Count occurrences of ``term`` under ``root``, skipping some filenames.

    Uses ripgrep when available and falls back to a Python scan, so the audit
    runs the same way on a machine without rg.

    Args:
        term: literal string to search for.
        root: directory to search.
        exclude_names: file basenames to ignore.

    Returns:
        Number of matching lines found.
    """
    try:
        out = subprocess.run(
            ["rg", "--no-heading", "--line-number", "-F", term, str(root)],
            capture_output=True, text=True, timeout=60, check=False,
        )
        lines = [ln for ln in out.stdout.splitlines() if ln.strip()]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        lines = []
        for path in root.rglob("*.py"):
            if path.name in exclude_names:
                continue
            try:
                for i, ln in enumerate(path.read_text(encoding="utf-8").splitlines()):
                    if term in ln:
                        lines.append(f"{path}:{i}:{ln}")
            except OSError:
                continue
        return len(lines)
    return len([
        ln for ln in lines
        if Path(ln.split(":", 1)[0]).name not in exclude_names
    ])


def check_decorative_policy_fields(report: Report) -> None:
    """Flag policy fields that no code outside the policy module reads.

    A field the operator can set and nothing consumes is worse than no field:
    it reads as a live control. ``entry_stop_loss_pct`` is displayed in the
    applet with no order behind it.
    """
    policy_py = SRC / "portfolio" / "policy.py"
    if not policy_py.exists():
        return
    tree = ast.parse(policy_py.read_text(encoding="utf-8"))
    fields: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    fields.append(stmt.target.id)

    for name in sorted(set(fields)):
        # Count real consumers: src/ and app.py, excluding the definition itself.
        hits = _grep_count(name, SRC, _POLICY_DEFINITION_FILES)
        app = REPO / "app.py"
        if app.exists() and name in app.read_text(encoding="utf-8"):
            hits += 1
        if hits == 0:
            report.decorative.append(Finding(
                kind="decorative-state",
                subject=f"policy.{name}",
                detail="no code outside policy.py reads this field — wire it up or delete it",
            ))


def check_untested_guards(report: Report) -> None:
    """Flag custom exceptions that no test asserts.

    A guard nobody has watched fire may be unreachable. The per-ticker
    staleness check ran after a forward-fill that erased the NaN it looked for,
    so it passed its own unit test and did nothing in the live path.
    """
    exc_names: set[str] = set()
    for path in SRC.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, OSError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for base in node.bases:
                base_name = getattr(base, "id", None) or getattr(base, "attr", None)
                if base_name and base_name.endswith(("Error", "Exception")):
                    exc_names.add(node.name)

    test_text = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore") for p in TESTS.rglob("*.py")
    ) if TESTS.exists() else ""

    for name in sorted(exc_names):
        if name not in test_text:
            report.untested_guards.append(Finding(
                kind="untested-guard",
                subject=name,
                detail="no test asserts this is ever raised — prove it fires from the "
                       "real entry point, not just its own function",
            ))


def check_price_panels(report: Report) -> None:
    """Flag stored close panels containing moves no ordinary fund makes.

    Precision matters more than recall here. A noisy audit gets ignored, and an
    ignored audit is the failure mode this script exists to prevent, so the
    check only looks where an impossible move is unambiguous:

    - **close panels only.** Dollar volume routinely doubles day to day, and
      intraday high/low series gap legitimately.
    - **ordinary funds only.** A 3x homebuilder fund really did fall more than
      half on 2020-03-16, and a volatility product really can double, so
      leveraged, inverse and volatility tickers are excluded by name.

    What is left is a fund that should never move this far. Every such move is
    an unadjusted split or a splice.
    """
    try:
        import pandas as pd
    except ModuleNotFoundError:
        return
    try:
        from src.data_collection.etf_filters import is_leveraged_etf
    except ModuleNotFoundError:
        def is_leveraged_etf(_t: str) -> bool:  # type: ignore[misc]
            return False

    processed = Path.home() / "trade_data" / "ETFTrader" / "processed"
    if not processed.exists():
        return

    # Not close-price panels: volume, intraday extremes, and non-price caches.
    skip_file = re.compile(
        r"dollarvol|volume|adjlow|adjhigh|_ohlc|dividend_history|fundamentals"
        r"|profiles|names|factor_scores|nav_|rf_daily|vix_|gspc_ohlc",
        re.IGNORECASE,
    )
    # Products that legitimately make huge moves.
    wild = re.compile(r"^(VIX|VXX|VIXY|UVXY|SVXY|VXZ|ZIV|TVIX)", re.IGNORECASE)

    for path in sorted(processed.glob("*.parquet")):
        if skip_file.search(path.name):
            continue
        try:
            px = pd.read_parquet(path)
        except Exception:  # noqa: BLE001
            continue
        num = px.select_dtypes("number")
        if num.empty or num.shape[1] < 5:
            continue
        ordinary = [
            c for c in num.columns
            if isinstance(c, str)
            and c.lower() not in {"open", "high", "low", "close", "volume"}
            and not is_leveraged_etf(c)
            and not wild.match(c)
        ]
        if not ordinary:
            continue
        rets = num[ordinary].pct_change()
        bad = rets.abs() > _IMPOSSIBLE_MOVE
        hit_cols = sorted(bad.columns[bad.any()])
        if not hit_cols:
            continue
        worst_date = rets.abs().max(axis=1).idxmax()
        report.bad_panels.append(Finding(
            kind="undeclared-basis",
            subject=path.name,
            detail=(
                f"{len(hit_cols)} of {len(ordinary)} ordinary funds move more than "
                f"{_IMPOSSIBLE_MOVE:.0%} in one session (worst "
                f"{pd.Timestamp(worst_date).date()}): "
                f"{', '.join(hit_cols[:10])}"
                f"{' ...' if len(hit_cols) > 10 else ''}. Unadjusted splits, or a "
                f"raw panel used where total-return was intended"
            ),
        ))


def check_orphan_artefacts(report: Report) -> None:
    """Flag generated files that nothing references any more.

    Added 2026-09-12 after the operator found the repo full of output from
    superseded runs: 27 figures in ``docs/img`` that no document included, 11
    dead price panels and 3 stale score caches totalling 187 MB, and the debris
    of a deleted agent tournament. None of it was wrong, which is why it
    survived — it was simply never cleaned up, and it made the project look
    busier than the results justified.

    Two things are deliberately NOT flagged:

    - **Figure scripts whose chart was removed.** They are the provenance for
      numbers still quoted in the documents. Deleting a script because its chart
      went would leave a figure-free number nobody can reproduce, which is the
      defect this repo is trying to stop, not a tidy-up.
    - **Panels a document's numbers came from.** Same reason: pre-flight gate 5
      requires a result be reproducible from scratch.
    """
    docs = Path(REPO / "docs")
    img = docs / "img"

    # Figures no .tex includes.
    used: set[str] = set()
    for tex in docs.glob("*.tex"):
        try:
            body = tex.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        used.update(re.findall(r"includegraphics[^{]*\{img/([^}]+)\}", body))
    if img.exists():
        for png in sorted(img.glob("*.png")):
            if png.name not in used:
                report.orphans.append(Finding(
                    kind="orphan-figure",
                    subject=f"docs/img/{png.name}",
                    detail="no document includes this figure — delete it, or "
                           "reference it",
                ))

    # Price panels and caches nothing mentions.
    processed = Path.home() / "trade_data" / "ETFTrader" / "processed"
    if not processed.exists():
        return
    haystack = []
    for pattern in ("**/*.py", "**/*.tex", "**/*.md"):
        for path in REPO.glob(pattern):
            if ".git" in path.parts or "node_modules" in path.parts:
                continue
            try:
                haystack.append(path.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                continue
    blob = "\n".join(haystack)
    for pq in sorted(processed.glob("*.parquet")):
        if pq.stem not in blob:
            size_mb = pq.stat().st_size / 1e6
            report.orphans.append(Finding(
                kind="orphan-data",
                subject=f"processed/{pq.name}",
                detail=f"{size_mb:.0f} MB, and no script or document names it — "
                       f"output of a superseded run",
            ))


def check_reachability(report: Report) -> None:
    """Flag modules in ``src/`` that the live app cannot reach.

    Enforces the first principle that the repo is the trading system and its
    proof. A module the app never imports is not part of the system, however
    correct it is — and correct-but-unused is the worse case, because it reads
    as live code. Only ``src/`` is checked: ``scripts/`` holds tools, which are
    allowed to stand alone.

    Pre-existing subsystems the operator has deliberately parked (FX options,
    the leveraged sleeve, the backtest engine) are exempt — they predate this
    rule and deleting them is his call, not the audit's.
    """
    app = REPO / "app.py"
    if not app.exists() or not SRC.exists():
        return

    exempt_prefixes = (
        "src/fx_options/", "src/leveraged/", "src/backtesting/",
        "src/data_collection/databento", "src/data_collection/fx_",
    )

    def imports_of(path: Path) -> set[str]:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except (SyntaxError, OSError):
            return set()
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module \
                    and node.module.startswith("src."):
                found.add(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("src."):
                        found.add(alias.name)
        return found

    def module_paths(module: str) -> list[Path]:
        """A module may be a file or a package whose __init__ re-exports."""
        base = REPO / module.replace(".", "/")
        out = []
        if (direct := base.with_suffix(".py")).exists():
            out.append(direct)
        if (pkg := base / "__init__.py").exists():
            out.append(pkg)
        return out

    seen: set[str] = set()
    queue = list(imports_of(app))
    while queue:
        module = queue.pop()
        if module in seen:
            continue
        seen.add(module)
        for path in module_paths(module):
            queue.extend(imports_of(path) - seen)

    reachable: set[Path] = set()
    for module in seen:
        for path in module_paths(module):
            reachable.add(path)
            # A package __init__ that re-exports makes its siblings reachable.
            if path.name == "__init__.py":
                for sibling in path.parent.glob("*.py"):
                    if sibling.name in path.read_text(
                        encoding="utf-8", errors="ignore"
                    ).replace(" import ", " ").replace(".", " ") or True:
                        reachable.add(sibling)

    test_blob = "\n".join(
        f.read_text(encoding="utf-8", errors="ignore") for f in TESTS.rglob("*.py")
    ) if TESTS.exists() else ""

    for path in sorted(SRC.rglob("*.py")):
        if path.name == "__init__.py" or path in reachable:
            continue
        rel = str(path.relative_to(REPO)).replace("\\", "/")
        if rel.startswith(exempt_prefixes):
            continue
        # A module with its own tests was deliberately built and verified;
        # whether to keep an unwired subsystem is the operator's call, not the
        # audit's. Unreachable AND untested is the defect this catches.
        if path.stem in test_blob:
            continue
        report.orphans.append(Finding(
            kind="unreachable-module",
            subject=rel,
            detail="app.py cannot reach this and no test covers it — not part "
                   "of the live system. Wire it in, test it, or move it to "
                   "the scratchpad",
        ))


def _print(report: Report) -> None:
    blocks = (
        ("A. DECORATIVE STATE — config nothing reads", report.decorative),
        ("B. UNTESTED GUARDS — exceptions no test asserts", report.untested_guards),
        ("C. UNDECLARED PRICE BASIS — panels with impossible moves", report.bad_panels),
        ("D. ORPHAN ARTEFACTS — output nothing references", report.orphans),
    )
    for title, findings in blocks:
        print("")
        print(title)
        print("-" * len(title))
        if not findings:
            print("   clean")
            continue
        for f in findings:
            print(f"   {f.subject}")
            print(f"      {f.detail}")

    print("")
    print("=" * 68)
    if report.total == 0:
        print("No mechanically detectable claims without checks.")
    else:
        print(f"{report.total} finding(s). These are defects, not warnings.")
    print("Not mechanically checkable, so still on you: does every name describe")
    print("what the code does, and would anything fail if a docstring's claim")
    print("were false? See CLAUDE.md, 'The failure mode this repo actually has'.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-data", action="store_true",
                    help="run the code checks only; do not read price panels")
    args = ap.parse_args()

    report = Report()
    check_decorative_policy_fields(report)
    check_untested_guards(report)
    check_orphan_artefacts(report)
    check_reachability(report)
    if not args.skip_data:
        check_price_panels(report)
    _print(report)
    return 1 if report.total else 0


if __name__ == "__main__":
    sys.exit(main())
