"""Find the things this repo asserts that nothing verifies.

Every defect found on 2026-09-12 was the same species: a name, a config field, a
guard or a docstring stated something, and nothing anywhere checked it. The code
read as finished work and was actively misleading. See the section "Claims must be
checkable" in ~/.claude/CLAUDE.md.

A rule in a markdown file is a promise. This script is a check. It looks for the
defect classes that can be found mechanically:

  A. **Decorative state** — a policy field no live code path reads. Found
     ``entry_stop_loss_pct`` (displayed, never placed) and ``min_weight`` /
     ``max_weight`` (never passed to the rank optimiser).
  B. **Untested guards** — a custom exception that no test ever asserts. A guard
     nobody has watched fire is a guard that may be unreachable, which is what
     happened to the per-ticker staleness check: it sat after a ``.ffill()``
     that erased the evidence and could never trigger.
  C. **Unguarded price basis** — a panel the live loader can pick that carries
     moves no real fund makes, and that the live defences would let through.
     Unadjusted splits put VGT at -87% in a single session and nothing noticed
     for five months. The check drives the loader's basis guard and the hygiene
     screen on the real panels, so it proves the defences fire.
  D. **Orphan artefacts and unreachable code** — figures no document includes,
     data nothing names, modules that neither ``app.py`` nor a tool in
     ``scripts/`` can reach, and tests that exercise only such modules.
     Enforces the four tests in the project CLAUDE.md.
  E. **Tracked binaries** — a PDF, image, panel or other non-text file in git.
     The repo holds source text only; outputs are built locally.

Exit status is 1 if anything is flagged, so this can gate a commit.

Usage
-----
    python scripts/audit_claims.py
    python scripts/audit_claims.py --skip-data     # code checks only, no I/O
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import logging
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
TESTS = REPO / "tests"
SCRIPTS = REPO / "scripts"

sys.path.insert(0, str(REPO))

# Files that legitimately only *define* or *serialise* policy fields, so a
# mention inside them is not evidence that anything consumes the field.
_POLICY_DEFINITION_FILES = {"policy.py"}

# Strategy ideas the operator keeps but does not run (decision 2026-09-15): the
# FX options sleeve with its data collectors, and the leveraged sleeve. Exempt
# from the reachability check; they are not part of the live system.
_PARKED_IDEAS = (
    "src/fx_options/",
    "src/leveraged/",
    "src/data_collection/fx_",
    "src/data_collection/databento_fx_collector.py",
)

# Non-text or data files that never belong in git, whatever git's own text
# detection says about them (a CSV is text, but it is output, not source).
_BINARY_SUFFIXES = frozenset({
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".parquet", ".feather", ".pkl",
    ".pickle", ".npy", ".npz", ".h5", ".hdf5", ".xlsx", ".xls", ".zip", ".gz",
    ".db", ".sqlite", ".csv", ".ipynb",
})

# Binaries kept in git on purpose (operator decision 2026-09-15): the compiled
# strategy documents, so they can be read straight from the repo. Mirrors the
# ``!docs/*.pdf`` exception in .gitignore.
_TRACKED_BINARY_EXCEPTIONS = ("docs/*.pdf",)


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
    binaries: list[Finding] = field(default_factory=list)

    @property
    def total(self) -> int:
        return (len(self.decorative) + len(self.untested_guards)
                + len(self.bad_panels) + len(self.orphans) + len(self.binaries))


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
    """Flag impossible moves that the live price defences would let through.

    Two defences stand between a stored panel and the factor scores. The
    loader's basis guard (``pipeline._assert_total_return_basis``) refuses a
    panel that looks raw; the hygiene screen
    (``series_hygiene.flag_unhealthy_series``, as ``score_factors`` calls it)
    drops individual series carrying an unadjusted split. This check drives
    both on every panel the loader can pick, rather than re-deriving them, so a
    clean result proves the defences fire on the real data.

    A panel the guard refuses cannot be scored, so it is safe by construction.
    A panel the guard accepts is flagged only for moves the hygiene screen
    misses — those are the ones the live path would score.
    """
    try:
        import pandas as pd

        from src.data_collection.etf_filters import is_leveraged_etf
        from src.data_collection.series_hygiene import flag_unhealthy_series
        from src.portfolio import pipeline
    except ModuleNotFoundError as exc:
        report.bad_panels.append(Finding(
            kind="unguarded-basis",
            subject="imports",
            detail=f"cannot import the live price defences ({exc}) — the check did not run",
        ))
        return

    for name in pipeline._PROCESSED_FILENAMES:
        path = pipeline.DEFAULT_PROCESSED_DIR / name
        if not path.exists():
            continue
        prices = pd.read_parquet(path)
        try:
            pipeline._assert_total_return_basis(prices, source=name)
        except pipeline.RawPriceBasisError:
            continue  # refused on load: the live path can never score it
        # The screen logs every flagged ticker; the audit reports only misses.
        logging.disable(logging.WARNING)
        try:
            caught = set(flag_unhealthy_series(prices, drop_stale=True))
        finally:
            logging.disable(logging.NOTSET)
        ordinary = [
            c for c in prices.columns
            if isinstance(c, str) and not is_leveraged_etf(c)
        ]
        moves = prices[ordinary].pct_change(fill_method=None).abs() \
            > pipeline._IMPOSSIBLE_DAILY_MOVE
        uncaught = sorted(set(moves.columns[moves.any()]) - caught)
        if uncaught:
            report.bad_panels.append(Finding(
                kind="unguarded-basis",
                subject=name,
                detail=(
                    f"{len(uncaught)} ordinary funds move more than "
                    f"{pipeline._IMPOSSIBLE_DAILY_MOVE:.0%} in one session and pass "
                    f"both the loader's basis guard and the hygiene screen: "
                    f"{', '.join(uncaught[:10])}{' ...' if len(uncaught) > 10 else ''}. "
                    f"The live path would score them"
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

    Research scripts, and the panels behind numbers quoted in a document, live
    outside the repo and outside ``processed/`` (in the research workspace
    under ``~/trade_data/ETFTrader/research/``), so nothing here flags them.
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

    # Price panels and caches nothing mentions. This script is excluded from
    # the haystack: naming a file in a skip list is not a use of it.
    processed = Path.home() / "trade_data" / "ETFTrader" / "processed"
    if not processed.exists():
        return
    haystack = []
    for pattern in ("**/*.py", "**/*.tex", "**/*.md"):
        for path in REPO.glob(pattern):
            if ".git" in path.parts or path.resolve() == Path(__file__).resolve():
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


def _module_imports(path: Path) -> set[str]:
    """Dotted module names a file imports, with relative imports resolved.

    ``from x import y`` contributes both ``x`` and ``x.y``, because ``y`` may be
    a submodule. Imports inside functions count: a lazy import is still a use.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except (SyntaxError, OSError):
        return set()
    package = path.relative_to(REPO).with_suffix("").parts[:-1]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)]
                stem = ".".join(base + ((node.module,) if node.module else ()))
            else:
                stem = node.module or ""
            if stem:
                found.add(stem)
            found.update(f"{stem}.{alias.name}" if stem else alias.name
                         for alias in node.names)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


def _resolve(module: str) -> list[Path]:
    """Files in this repo that a dotted import name refers to.

    Scripts import their siblings by bare name (``from ib_wait import ...``),
    so ``scripts/`` is searched as well as the repo root.
    """
    out: list[Path] = []
    for base in (REPO / module.replace(".", "/"), SCRIPTS / module):
        if (file := base.with_suffix(".py")).exists():
            out.append(file)
        if (pkg := base / "__init__.py").exists():
            out.append(pkg)
    return out


def check_reachability(report: Report) -> None:
    """Flag code no live path reaches, and tests that only exercise such code.

    Enforces the four tests of the project CLAUDE.md. The roots are ``app.py``
    (test 1) and every tool in ``scripts/`` (test 3); anything they import,
    transitively, is part of the system. A module outside that set is not,
    however correct or well tested — correct-but-unused reads as live code,
    which is the worse case. A test that imports nothing reachable tests nothing
    the system runs (test 2).

    Parked strategy ideas are exempt by operator decision (2026-09-15): the FX
    options and leveraged sleeves are kept as unproven ideas, not live code, so
    they are neither flagged nor counted as part of the system.

    Whether each script is a genuine tool rather than a finished one-off is not
    mechanically checkable; that stays with the reviewer.
    """
    roots = [REPO / "app.py", *sorted(SCRIPTS.glob("*.py"))]
    reachable: set[Path] = set()
    queue = [p for p in roots if p.exists()]
    while queue:
        path = queue.pop()
        if path in reachable:
            continue
        reachable.add(path)
        for module in _module_imports(path):
            queue.extend(t for t in _resolve(module) if t not in reachable)
        # Importing a module executes every enclosing package __init__.
        parent = path.parent
        while parent != REPO and (init := parent / "__init__.py").exists():
            if init not in reachable:
                queue.append(init)
            parent = parent.parent

    for path in sorted(SRC.rglob("*.py")):
        if path.name == "__init__.py" or path in reachable:
            continue
        if str(path.relative_to(REPO)).replace("\\", "/").startswith(_PARKED_IDEAS):
            continue
        report.orphans.append(Finding(
            kind="unreachable-module",
            subject=str(path.relative_to(REPO)).replace("\\", "/"),
            detail="neither app.py nor a tool in scripts/ can reach this — not part "
                   "of the system. Wire it in, or delete it (git history keeps it)",
        ))

    if not TESTS.exists():
        return
    for path in sorted(TESTS.rglob("test_*.py")):
        targets = {t for m in _module_imports(path) for t in _resolve(m)}
        if not targets & reachable:
            report.orphans.append(Finding(
                kind="unreachable-test",
                subject=str(path.relative_to(REPO)).replace("\\", "/"),
                detail="imports nothing the live system reaches — it tests code "
                       "that does not run. Delete it with that code",
            ))


def check_tracked_binaries(report: Report) -> None:
    """Flag non-text and data files tracked in git.

    The repo holds source text only: code, tests, config and the ``.tex`` /
    ``.md`` documents. PDFs, figures, panels, notebooks and run outputs are
    built or kept locally and never committed (operator decision, 2026-09-14).
    Git's own text detection catches anything the suffix list misses. The one
    exception is the compiled strategy documents in ``docs/``.
    """
    try:
        out = subprocess.run(
            ["git", "ls-files", "--eol"], cwd=REPO,
            capture_output=True, text=True, timeout=60, check=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired) as exc:
        report.binaries.append(Finding(
            kind="tracked-binary",
            subject="git",
            detail=f"cannot list tracked files ({exc}) — the check did not run",
        ))
        return
    for line in out.splitlines():
        meta, _, path = line.partition("\t")
        if not path or any(fnmatch.fnmatch(path, p) for p in _TRACKED_BINARY_EXCEPTIONS):
            continue
        if meta.startswith("i/-text") or Path(path).suffix.lower() in _BINARY_SUFFIXES:
            report.binaries.append(Finding(
                kind="tracked-binary",
                subject=path,
                detail="non-text or data file in git — build it locally, add its "
                       "pattern to .gitignore and untrack it (git rm --cached)",
            ))


def _print(report: Report) -> None:
    blocks = (
        ("A. DECORATIVE STATE — config nothing reads", report.decorative),
        ("B. UNTESTED GUARDS — exceptions no test asserts", report.untested_guards),
        ("C. UNGUARDED PRICE BASIS — impossible moves the live defences miss",
         report.bad_panels),
        ("D. ORPHAN ARTEFACTS — output and code nothing live reaches", report.orphans),
        ("E. TRACKED BINARIES — non-text files in git", report.binaries),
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
    print("were false? See ~/.claude/CLAUDE.md, 'Claims must be checkable'.")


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
    check_tracked_binaries(report)
    if not args.skip_data:
        check_price_panels(report)
    _print(report)
    return 1 if report.total else 0


if __name__ == "__main__":
    sys.exit(main())
