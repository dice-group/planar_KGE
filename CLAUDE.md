# CLAUDE.md — planar_KGE

This repo is a **paper reproduction package**, scoped strictly to two
documents it ships at its own root:

- `Evaluation_of_KGE_algorithms_using_Planar_Graphs-1.pdf` — the paper
- `Supplementary_Material.pdf` — its supplement

`docs/EXPERIMENTS.md` is the index built from those two PDFs: every figure,
table, and the script/module that should produce it.

## The scoping rule

**Code, comments, scripts, or analysis modules that do not serve a claim,
table, or figure in the paper or the supplement do not belong in this
repo.** If a piece of code cannot be traced to a row in
`docs/EXPERIMENTS.md`, that is a signal to either add the missing row (if
it genuinely serves the paper) or flag the code for removal — not to leave
it in place on the assumption it might be useful.

This applies to:
- **Generators, dials, and sweeps** with no cell/analysis the paper or
  supplement actually uses (e.g. a dial whose only consumer prints numbers
  no table cites).
- **Analysis/figure scripts** built for a different figure set than the
  one in `docs/EXPERIMENTS.md` — including internal figure/table naming
  invented by earlier drafts of this codebase (`fig1`..`fig11`, `T1`..`T5`,
  `Theorem N`/`Lemma N`/`Proposition N`) that does not correspond to
  anything in the shipped PDFs. Cite paper content by what the PDF itself
  says (section title, "Figure 1", "the closure identity"), never by a
  numbering scheme that isn't in either shipped document.
- **Docstrings and comments** that argue for the paper's claims, recap
  history, or narrate internal round/codename references
  (`item A`/`round-1`/`R9(a)`-style labels). Keep only what a reader needs
  to use the code correctly or avoid a specific, known mistake.

## Comments read standalone, not paper-defensive

This repo should read as a complete, self-contained project — understandable
without the parent monorepo and without having opened either shipped PDF.
Docstrings and comments describe what the code computes and why, in neutral
technical terms ("the premise rate P_self = P[‖r‖ < ‖ε‖]"), never as a claim
attributed to an external authority ("the paper asserts...", "the paper's
prediction is..."). A script whose whole purpose is reproducing one
specific paper artifact may name it in its header (`01_realization_heatmap.sh`
naming Figure 1 is fine); that is different from arguing the paper's case
inside a docstring. No mentions of the parent monorepo's paths, docs, or tex
variants anywhere under `src/`/`main.py`/`scripts/` — that context belongs
only in `docs/EXPERIMENTS.md`.

## On the parent monorepo

This repo was promoted out of a larger monorepo at `/data/cs/patternkg/`.
That parent's own docs (`docs/EXPERIMENTS.md`, `THEORY.md`, etc.) describe a
**different, larger project** with more paper drafts (`new.tex`,
`new_updated.tex`, `new_v2.tex`, `new_v3.tex`, plus an "additional results"
companion the supplement explicitly says the main paper does not depend
on). None of that is authoritative here. If something is needed from the
parent (as the supplement was), copy the specific artifact in, verify it
against the two PDFs already in this repo directly, and document the
verification in `docs/EXPERIMENTS.md` — do not cite the parent's docs as
ground truth for what belongs in this package.
