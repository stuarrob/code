# CLAUDE.md — ETFTrader

Guidance for Claude (and any AI assistant) working in this repo. Read this fully before
making non-trivial changes. Ask if anything here conflicts with what the user requests.

## First principles (these govern everything below)

**Tell the truth.** State the result, including when it is bad, weak, or kills the
idea. Never frame a poor result as progress. If a number is unimpressive, say it is
unimpressive. The operator has thirty years in markets and can handle a negative
answer; what he cannot use is a positive-sounding one that is wrong. This rule exists
because it was broken repeatedly: a strategy was described as validated for months
before anyone tested it against picking thirty names at random, which it loses to.

**Test against the honest null.** Every claim of skill needs the dumbest credible
alternative beside it — random selection, equal weight, the index, the same
exposure without the timing. A result with no null is not a result. Ask what would
have to be true for this to be luck, then measure that.

**Occam's razor.** Prefer the simplest explanation that fits, and the simplest
method that works. If a simple version has not been tried, the complicated one is
not yet justified. Most of what looked like signal in this repo was exposure,
survivorship, or a data defect — check those three before proposing anything
cleverer.

**Parsimony in output.** One decisive test beats six suggestive ones. One table
beats three paragraphs. Volume of output is not evidence of work and it disguises
how thin the results are.

**The repo is the trading system and its proof. Nothing else.** Every tracked
file must pass one of four tests, and you must be able to say which:

1. the live app reaches it (`app.py` imports it, directly or transitively);
2. it tests something the live app reaches;
3. it is a tool that builds the system's data or checks the repo;
4. it is a document or a rule the operator reads.

A file passing none of these goes in the session scratchpad and stays there —
never in `src/`, `scripts/` or `docs/`. That includes code that works and is
tested but is not wired in: correct and unused is still clutter, and it reads as
part of the system when it is not.

Exploratory scripts are scratchpad work by default. A script that answered a
question has done its job — the answer belongs in the document, the script does
not belong in the repo. If the question reopens, re-run it on current data
rather than resurrecting stale machinery. `scripts/audit_claims.py` checks
reachability, so this is enforced rather than remembered.

## Operating standard (read this first, applies to every task)

**Rigour, discipline, accuracy — non-negotiable.** The user is deploying real money and
reading these documents to reason about a system that governs it. A stale figure in a
doc is a defect of the same class as a bug in the code. An unverified claim about a paid
service is a defect that costs the user real money (this has happened in this repo — see
`~/.claude/projects/c--Users-stuar-code-ETFTrader/memory/rule_verify_before_recommending.md`
and `.../rule_rigour_discipline_accuracy.md`).

Concrete rules — apply on every task, no exceptions:

- **Full sweep on any update.** When updating a document, code file, or config to reflect
  a change, grep the whole file (or repo) for the old value(s), old phrasing, and related
  concepts before declaring done. When updating a section title or table entry, verify the
  surrounding descriptive text is not now contradicted. Titles like "currently degraded"
  or "Position count of 28 exceeds the target of 20" carry semantic weight that must be
  updated in sync with the numbers.

- **Verify before you recommend.** Do not make factual claims about external APIs, pricing
  tiers, feature gates, or vendor capabilities from general knowledge. Verify against
  vendor docs read this session, or an actual API probe on the current tier, or label the
  claim as unverified. Never recommend a paid subscription or upgrade based on
  extrapolation from "typically" or "usually".

- **Test what you write against reality.** If code is committed, run the relevant pytest
  subset. If a `.tex` doc is updated, recompile it (`pdflatex docs/*.tex`) and open the
  PDF. If a data source is added, probe it. If a config is changed, load it through the
  loader. Theoretical correctness is not shippable.

- **The user is not the QA layer.** Every defect that reaches the user costs their trust
  and their time. Silent partial completion is worse than reported partial completion —
  if a task has residuals, list them explicitly. Do not gloss.

- **Report what changed and what was verified.** After any non-trivial edit, list the
  specific changes made and the specific checks that passed (grep for old values ran
  clean, tests passed, PDF recompiled, endpoint returned 200 with expected shape).

- **Write clearly, simply, precisely and accurately.** This governs every response and every
  document. Short sentences. Plain words. No throat-clearing, no hedging, no padding. Say the
  thing, then support it. Precision and simplicity are not in tension — if a simple sentence
  can't carry the claim accurately, the claim is not yet understood well enough to write down.

- **Common sense first.** Before reaching for a model, an estimator or a regression, ask what
  the obvious practical answer is. An ETF publishes a brochure saying what kind of fund it
  is — read the label before inferring the style from returns. The simple answer is usually
  right, is always cheaper, and is verifiable. Reach for the clever method only after the
  obvious one has been tried and found insufficient, and say why it was insufficient.

- **Every answer ends with the next steps, and they are unmissable.** Close with a short
  numbered list of what happens next and who does it. If work was not done, the FIRST line
  of the answer says what is blocking it, in one sentence. Never bury a blocker inside an
  explanation. The operator should not have to read a long answer twice to find out what he
  is being asked to decide.

- **Length is a failure mode.** Lead with the answer. If the reasoning runs longer than the
  conclusion, cut the reasoning, not the conclusion. A table and a verdict beat six
  paragraphs. Past roughly one screen, a response needs cutting, not another section.

- **No result is reported until it has passed pre-flight.** A backtest number, a
  strategy-versus-benchmark comparison, a "validated" claim — none of it goes into a
  document, a memory file, or a message to the operator until
  `scripts/preflight_backtest.py` has been run on the exact inputs and its output is
  attached. This rule exists because on 2026-09-12 every headline result in the repo
  turned out to be wrong, and none of the failures were visible at the point of
  reporting: the quality and volatility factors had returned NaN at every rebalance date
  for thirteen years and been silently replaced by a constant; the price cache spliced
  raw onto dividend-adjusted data and nobody compared a single close against an outside
  source; the universe held a fund decayed to $0.0003 that momentum then ranked in the
  top 30; a benchmark was quoted from a different data basis than the strategy. The
  pre-flight gates, each of which would have caught one of those:
  1. **Factor coverage.** Every factor scores ≥ 50% of the universe at ≥ 90% of
     rebalance dates. A factor that is NaN gets ranked as a constant by the integrator —
     that is a silent failure, and the check is the only thing that surfaces it.
  2. **Data basis.** Strategy and benchmark come from the *same* price panel, and the
     panel's basis (raw vs dividend-adjusted, source, splice-free) is stated in the
     result. Every date on which the cross-section moves more than 4% in median absolute
     terms is listed and each is explained (real market day, or data defect).
  3. **Universe hygiene.** No dead, frozen, stub or noise series; no leveraged or inverse
     fund; the exclusion list and its reasons are in the result.
  4. **Cache freshness.** A scores cache is used only if its rebalance schedule matches
     what the current panel would produce; otherwise it is recomputed. Caches keyed on
     data that cannot verify their source are deleted before a validation run.
  5. **Reproduction.** A number is "verified" only after it has been reproduced from
     scratch — caches deleted, script re-run — and the two agree. A number that has been
     produced once is a draft.
  6. **Provenance.** Every number in a document names the script, the panel, the universe
     size and the factor coverage it came from. "From the July run" is not provenance.
  A result that fails a gate is reported *as failing the gate*, with the gate named — never
  quietly, never as a caveat in a footnote, and never alongside a headline that the gate
  contradicts.

- **If a request contradicts a rule here, STOP AND ASK. Do not proceed.**
  Halt and say plainly what rule the request breaks and what that rule was protecting
  against — "tell me what I broke". Then wait. Two or three sentences, no lecture.
  This includes requests that assume something the repo has already measured and
  disproved: name the result and its date, then wait.

  The operator decides and may overrule anything here, and **reserves the right to
  re-edit this file at any time**. What he will not accept is discovering after the fact
  that a rule was silently dropped. When a decision reverses something recorded here,
  update this file in the same pass.

- **When in doubt on scope, do the full sweep.** The user's stated ethos is "sharp,
  focussed and value-creating." A slow, thorough response beats a fast, sloppy one.
  When time pressure or task ambiguity conflicts with rigour, choose rigour. If the task
  genuinely cannot be completed rigorously in the available time, report the state and
  ask for direction — do not ship a half-completed pass.

## Claims must be checkable

Everything here that states something is a claim: a name, a docstring, a config field,
a guard, a caption, a number. A claim nothing verifies is a defect even when the code
runs clean — this is how the repo came to look professional while misleading.

- **If nothing would fail when a claim is false, the claim is decoration.** Make it real
  or delete it. Apply this test to your own work before calling it done.
- **Config that no live path reads is a defect.** Wire it up or remove it.
- **A guard is proven by watching it fire**, driven from the real entry point. A passing
  test on the function says nothing about whether the function is reachable.
- **Names and citations must match behaviour.** If they don't, rename the code or
  implement the claim.
- **Data states its basis where it is loaded** — raw, adjusted, total-return — asserted,
  not assumed. Strategy and benchmark come off the same basis.
- **Stale text is a bug.** A comment or caption that has become false misleads as
  effectively as wrong code and survives longer. Grep for the old claim on every change.
- **Report a defect the moment you find it**, even when it makes finished work look
  unfinished. The operator is not the QA layer.

- **Clean up your own output in the same pass.** A superseded panel, an orphan
  figure, a script for a chart nobody includes — none of it is wrong, which is why
  it survives, and it makes the project look busier than the results justify. The
  exception is provenance: never delete the script or panel a quoted number came
  from, because an unreproducible number is the worse defect.

`scripts/audit_claims.py` checks all of this mechanically and exits non-zero:
decorative config, exceptions no test asserts, panels on the wrong price basis,
and orphan figures and data. **Run it before saying any change is complete, and
act on what it reports rather than explaining it away.**

## Writing documents (applies to every `.tex`, `.md` and ADR in this repo)

The reader has thirty years in investment banking and a PhD. He reads these to decide
where real money goes, and he needs to be **convinced, not pleased**. A document that
looks good and has lost its numbers has failed worse than one that is ugly and complete.
This was got wrong once already (Sept 2026: both strategy documents were restyled into
readable commentary that dropped the parameter tables, the mechanics and the benchmark
comparisons — and were rejected as "a simple magazine").

Six rules, in priority order:

0. **Evidence density comes first; style serves it.** Every document must set out
   *what* the strategy does — mechanics, parameters, lookback windows, construction rules,
   exactly enough to reimplement it; *how* it was tested — data, windows, costs, benchmark,
   method; and *why* it works or doesn't. Each of those is backed by a table of numbers,
   not a sentence about numbers. Results are always shown against the benchmark, and
   always over the full window **and** trailing 5 and 3 years. A section with no numbers
   in it is commentary, and commentary is not what these documents are for. Never
   describe the current live position in a strategy document — that is the applet's job.
   Never drop a table to make room for prose.

1. **Clear, informal style — but accurate and precise.** Write like a smart colleague
   explaining something over coffee, not like a journal submission. Contractions are fine.
   "This doesn't work" beats "this is suboptimal." Informality is about *tone*, never about
   rigour: every number still traces to a verifiable source, and every claim is still
   labelled by confidence.
2. **Simplicity of argument and tone.** One line of reasoning, followed to its end. If a
   section needs three caveats to survive, the argument is probably wrong — fix the argument
   rather than armouring it. Cut hedging. State the conclusion, then support it.
3. **Keep documents short — by cutting prose, never by cutting numbers.** Length is a cost,
   not a signal of effort. If a paragraph can go, it goes. Prefer a table to three
   paragraphs, and put a chart *alongside* the table, not instead of it — the chart is for
   intuition, the table is for verification, and the reader needs both. Target: the whole
   argument in one sitting, with every claim checkable from the page it's on.
4. **Always open with an executive summary, and make it exactly one page.** Not two, not a
   page and a half — one. It must stand alone: a reader who stops there should know the
   conclusion, the evidence for it, and what to do next. Design it to *carry the central
   conclusion*, not to introduce the document. That means the main finding is stated
   outright, in plain words, near the top — set in a callout box (`summarybox` /
   `verdictbox`), not buried in a paragraph of context. Follow it with the two or three
   numbers that prove it, tabulated, and a single decisive chart if one exists. If the
   conclusion is bad news, the summary says so in the first sentence.
5. **Lots of graphics, and they must be intuitive.** Prefer charts to prose for anything
   involving a time series, a distribution, or a comparison. Every figure needs a caption
   that states what the reader should take from it — never just a restatement of the axes.
   A figure that needs the body text to be understood should be redrawn. Put source figures
   in `docs/img/` and regenerate them from a script so they can be rebuilt.

Recompiling is still mandatory (see "Test what you write against reality") — a `.tex` change
is not done until `pdflatex` runs clean and the PDF has been opened and looked at, including
checking that no table or figure overflows the margin.

### `TECHNICAL_INVESTMENT_DOCUMENT` is the system of record

It is not a report about the strategy; it is the strategy's memory. If something is true
of what runs and it is not in there, the document is wrong and fixing it is the task.

It must answer three things without being asked:

1. **What the live system actually does** — not what it was designed to do. Mark every
   place the implementation differs from the intent with `ad{}`, where the parameter
   appears.
2. **What the universe is, how it was chosen, and what that choice costs.** The selection
   rule gets the same scrutiny as a factor: what it is, why, what the alternative scored,
   what bias it introduces.
3. **What is known broken versus merely unproven** — two lists, never merged. A defect
   gets an action; an open question gets the test that would settle it.

Keep a **true-state section** current: what runs, known defects, open questions. Update
it in the same pass as any change to the strategy path. A stale true-state section is the
worst defect in the repo, because it is the thing the operator trusts most.

### House style — use it, don't reinvent it

Presentation should be **modern but understated**: sleek, calm, generous whitespace, a
restrained palette. Never colour-blocked tables, never heavy rules, never a centred slab of
a title page.

- **LaTeX:** `\usepackage{etftrader}` ([docs/etftrader.sty](docs/etftrader.sty)). It carries
  the palette, typography, section styling, hairline tables, caption style, and the
  `summarybox` / `verdictbox` callouts. Don't redefine colours or spacing locally — if the
  style is missing something, add it to the `.sty` so every document inherits it.
- **Charts** are built in the scratchpad, not the repo — chart code is research code
  (see First principles). A `plot_style` helper carrying the palette below lives in the
  scratchpad alongside the figure scripts; copy it forward rather than tracking it. The
  figure lands in `docs/img/` (gitignored) and its finished form is the PDF.
- **The palette**, shared by both: deep teal `#1F5F5B` is the strategy / primary; clay
  `#B8643C` is the benchmark or null it is measured against; ochre `#C9A227` is a third
  series; greys are structure; muted red `#9E3B32` and green `#3F7355` mean loss and gain.
  Teal versus clay is the workhorse contrast — strategy against honest benchmark — so keep
  that pairing consistent across every document.
- Tables: `booktabs` only, no vertical rules. Figures: PNG at dpi ≥ 150 in
  [docs/img/](docs/img/), regenerated from a committed script so they can be rebuilt.

## What this repo is

A Python 3.10+ quantitative ETF / FX trading project. Real money flows through this code
via Interactive Brokers, so correctness and conservatism matter more than cleverness.

Layout:
- [src/](src/) — the package. All reusable logic lives here.
  - [src/backtesting/](src/backtesting/) — engine, metrics, cost & slippage models
  - [src/data_collection/](src/data_collection/) — yfinance, IB, Databento collectors
  - [src/factors/](src/factors/) — momentum / quality / value / volatility factors
  - [src/fx_options/](src/fx_options/) — FX option data and vol surface
  - [src/leveraged/](src/leveraged/) — leveraged ETF handling
  - [src/portfolio/](src/portfolio/) — position management, stop-loss, sizing
  - [src/utils/](src/utils/) — shared helpers (logging, ETF names)
- [notebooks/](notebooks/) — research and execution surfaces. They import from `src/`.
- [signals/](signals/) — FX signal generation
- [scripts/](scripts/) — daily cron shell scripts
- [tests/](tests/) — pytest suite

Config: [pyproject.toml](pyproject.toml), [pytest.ini](pytest.ini),
[requirements.txt](requirements.txt).

## Code style — Python

- **Type hints everywhere.** Annotate all public function signatures and dataclass fields.
  Match the style in [src/factors/base_factor.py](src/factors/base_factor.py).
- **Google-style docstrings** with a 1-line summary, then `Args:` / `Returns:` blocks.
  Don't paraphrase what the code does — explain shapes, units, and invariants
  (e.g. "prices: DataFrame with tickers as columns, dates as index, forward-filled").
- **Use the project logger**, never `print`, in `src/`:
  ```python
  from src.utils.logging_config import get_logger
  logger = get_logger(__name__)
  ```
  Prints inside notebooks are fine for exploration.
- **Dataclasses for config** (see `BacktestConfig`). **ABCs for extension points**
  (see `BaseFactor` in [src/factors/base_factor.py](src/factors/base_factor.py)).
- **No bare `except:`** and no silent swallowing — at minimum `logger.warning(...)` with the
  exception. Catch the narrowest exception type that makes sense.
- **No magic numbers in trading logic.** Promote them to module-level constants or fields on
  a config dataclass. A future reader needs to see what `0.02` means.
- **Don't refactor "while you're in there."** Bug fixes don't get cleanup; one-shot scripts
  don't get helpers. Three similar lines beat a premature abstraction.

## Code style — quantitative correctness

These rules exist because they have bitten this codebase or codebases like it. Treat them
as non-negotiable.

- **No look-ahead bias.** When computing a signal at time `t`, only use data with index
  `< t`. If you genuinely mean `<= t` (T+0 fill), say so in the docstring and add a test.
- **Explicit alignment** for time-series joins. Always use `.reindex(...)` / `.align(...)`
  on a known index. Never rely on positional joins of `pd.DataFrame` / `pd.Series`.
- **Returns vs. prices**: name variables unambiguously (`prices`, `returns_d`, `log_returns`,
  `excess_returns`) and document units in the docstring. Mixing the two silently is the
  classic backtest bug.
- **Costs and slippage** go through the cost model in [src/backtesting/](src/backtesting/).
  Don't recompute fees ad-hoc inside a strategy or notebook.
- **NaN handling** is explicit. Decide and document: drop, forward-fill (with a max gap),
  or treat as a signal of "no position." Don't let NaNs propagate silently.
- **Timezone-aware timestamps** for any code touching market data. Mixing naive and aware
  timestamps will hard-error in pandas — make the choice once, at the data boundary.

## Testing

- Framework: pytest, configured in [pytest.ini](pytest.ini). Coverage runs HTML +
  term-missing — keep it from regressing.
- **Markers** (apply them on every new test):
  - `unit` — pure logic, no I/O
  - `integration` — multiple modules, still local
  - `slow` — long-running
  - `requires_data` — needs an external dataset
- Quick-feedback loop: `pytest -m "not slow and not requires_data"`.
- **New code requires tests.** Bug fixes require a regression test that fails before the fix
  and passes after.
- **Mock IB.** Tests must never connect to a live broker — mock `ib_insync` clients at the
  module boundary.
- Minimum coverage targets for changes:
  - Factor calculations
  - Position sizing
  - Stop-loss / trailing-stop trigger conditions
  - Order construction (side, qty, type, tif, account)

## Notebooks

- **Import from `src/`.** Reusable logic does not live in a notebook. If you write
  something in a notebook that another notebook would also want, move it to `src/` and
  re-import.
- **Strip outputs before commit:**
  ```bash
  jupyter nbconvert --clear-output --inplace notebooks/<file>.ipynb
  ```
  Outputs leak data, balloon diffs, and sometimes contain credentials.
- **Never commit** account numbers, API keys, IB client IDs, or absolute machine-specific
  paths inside a notebook. Use environment variables or a gitignored config file.
- The execution notebooks ([02_execute_trades.ipynb](notebooks/02_execute_trades.ipynb),
  [03_leveraged_execute.ipynb](notebooks/03_leveraged_execute.ipynb)) are safety-critical
  — see the next section.

## Trading-safety rules (read carefully)

This codebase places real orders. Treat the following as safety-critical:

- **IB execution code** in [src/data_collection/](src/data_collection/) and the execution
  notebooks 02 / 03.
- **Order construction** anywhere — side, quantity, order type, time-in-force, account.
- **Stop-loss and trailing-stop logic** in [src/portfolio/](src/portfolio/).
- **Leveraged ETF rebalancing / decay** assumptions in [src/leveraged/](src/leveraged/).

Rules:

1. **Default to the paper-trading port.** Verify the IB connection target before running
   any execution cell. Never silently switch from paper to live — a switch is a deliberate,
   commented, user-confirmed action.
2. **Stop-loss and order-construction changes require explicit unit tests** that pin the
   trigger condition or the exact order payload. "Looks right" is not acceptable.
3. **Don't refactor execution code without explicit user approval**, even if it looks ugly.
4. **Fail loudly** in the trading path. Never `try/except: pass` around an order — if
   something is wrong, the right behavior is to halt, not to skip a fill silently.
5. **A factor that cannot score the universe halts the run.** `BaseFactor.validate_output`
   raises if more than `MAX_NAN_FRACTION` of a factor's scores are NaN. This exists because
   quality and volatility returned NaN for every ticker, every day, from the strategy's
   first live trade until 2026-09-12, and the integrator's `fillna(0.5)` hid it — the
   account ran a momentum/value book while every document said 35/30/20/15. Do not
   catch this exception; do not lower the threshold to make a run pass.
6. **The universe is screened on price history, not just on ticker.** `score_factors`
   applies `series_hygiene.drop_unhealthy_series(drop_stale=True)` after the ticker
   screen: dead stubs, frozen series, noise series and delisted funds are removed and
   listed on `ScoringResult.excluded_unhealthy`. The backtest diagnostic applies the same
   screen without `drop_stale` (point-in-time). The leveraged enumeration was extended to
   the full ProShares/Direxion families and `OUT_OF_MANDATE_TICKERS` catches crypto
   products on the curated list. If a new fund reaches the top-30 that shouldn't be
   there, the fix goes in one of those three places, with a test.
7. **Nothing about strategy performance is asserted without pre-flight.** See the
   operating standard. `scripts/preflight_backtest.py` must pass on the exact inputs.

## Workflow conventions for Claude

- **Plan non-trivial changes** before editing. For multi-file work, share the plan with the
  user first.
- **Don't throw the kitchen sink at subagents. Sonnet is the default.**
  Session budget is a hard constraint, and a run that dies halfway returns *nothing* — not
  partial results, nothing. This has already happened here: an 11-agent falsification programme
  burned the entire session limit and produced zero output.

  The rules, in order:
  1. **`model: 'sonnet'` on every subagent unless there is a stated reason not to.** Sonnet is
     fine for grunt work, which is most work: surveys, greps, spec extraction, file reading,
     mechanical reruns, chart generation. `'haiku'` for genuinely trivial passes. Escalating
     above sonnet needs a reason you could defend out loud.
  2. **Do the decisive work yourself, in the main loop.** The test the recommendation rests on,
     the final judgement, the number that goes in the document. Don't delegate the thing that
     matters and then have to trust it.
  3. **Cap fan-out at about four.** Four cheap agents that finish beat ten expensive ones that
     die. If a task seems to need ten, it needs better scoping, not more agents.
  4. **One sharp analysis beats six mediocre ones.** Breadth is usually procrastination. Ask
     what single test would settle the question, then run that.
  5. **Have long runs write to disk as they go**, so a session limit costs the tail rather than
     the whole thing.
  6. **Pace the work. Don't spend the whole session in one pass.** A big task is done in
     stages with a checkpoint between them — investigate, report, then build — so the
     operator can redirect before the expensive part, and so a session limit lands between
     stages rather than in the middle of one. Prefer several modest turns to one enormous
     one. Before spawning anything, ask whether a script in the main loop would answer it;
     it usually will.

  Corollary: don't reach for a workflow when a script will do. The question "is the timing
  signal real?" was settled by one 150-line script in the main loop, after a fleet of agents
  had already failed to answer it.

- **Run the relevant pytest subset** after edits (use markers; don't run the full suite for
  a one-line factor change).
- **Don't push, force-push, or open PRs** unless explicitly asked.
- **Don't widen scope.** This is a research repo; extra abstractions become foot-guns.
- **Match the existing style** before introducing new patterns. If you want to introduce
  one, propose it first.

## Recommended future guardrails (not yet enforced)

These are not configured today. If the user adopts them, the rules in this file should be
upgraded from "documented" to "enforced."

- **Linter / formatter:** [`ruff`](https://docs.astral.sh/ruff/) — single tool, replaces
  black + flake8 + isort. Suggested config: `select = ["E", "F", "I", "B", "UP", "SIM"]`,
  line length 100.
- **Type checker:** `mypy --strict` over `src/` (exclude `notebooks/`).
- **Pre-commit hooks:** `ruff`, `mypy`, and `nbstripout` so notebook outputs can't be
  committed by accident.
- **CI:** a `.github/workflows/test.yml` that runs `pytest -m "not slow and not requires_data"`
  plus the lint and type-check steps above.

If you (Claude) are asked to "set up tooling" or "add CI", this list is the starting point.
