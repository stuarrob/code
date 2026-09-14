---
paths:
  - "docs/**"
---
# Documents — ETFTrader specifics

The six writing rules, house style, palette and chart rules: `~/.claude/rules/documents.md`.

- **LaTeX:** `\usepackage{etftrader}` ([docs/etftrader.sty](../../docs/etftrader.sty)).
  Compile with `pdflatex docs/*.tex`.
- **Figures** land in [docs/img/](../../docs/img/) (gitignored); their finished form is the PDF.
- **The compiled PDFs are tracked in git** — the repo's one binary exception (operator
  decision 2026-09-15). Recompile and commit the PDF in the same change as its `.tex`.
- **Never describe the current live position in a strategy document** — that is the
  applet's job.

## `TECHNICAL_INVESTMENT_DOCUMENT` is the system of record

It is not a report about the strategy; it is the strategy's memory. If something is true
of what runs and it is not in there, the document is wrong and fixing it is the task.

It must answer three things without being asked:

1. **What the live system actually does** — not what it was designed to do. Mark every
   place the implementation differs from the intent with `ad{}`, where the parameter
   appears.
2. **What the universe is, how it was chosen, and what that choice costs.** The selection
   rule gets the same scrutiny as a factor: what it is, why, what the alternative scored,
   what bias it introduces.
3. **What is known broken versus merely unproven** — two lists, never merged. A defect
   gets an action; an open question gets the test that would settle it.

Keep a **true-state section** current: what runs, known defects, open questions. Update
it in the same pass as any change to the strategy path. A stale true-state section is the
worst defect in the repo, because it is the thing the operator trusts most.
