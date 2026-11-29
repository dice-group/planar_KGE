# Evaluation of KGE Algorithms Using Planar Graphs

This is the reproduction package for "Knowledge Graph Embeddings Under Planar
Structural Constraints: A Controlled Study" and its supplement. The reference PDFs are local files; manuscript sources
and their figures are in `paper/`.

## Installation and environment setup

```bash
bash scripts/00_setup_env.sh
.venv/bin/python main.py list
```

This sets up a `.venv` (Python 3.11) and installs everything in
`requirements.txt`, including [dicee](https://github.com/dice-group/dice-embeddings),
the library we train embeddings with.

## Synthetic graph generation

`main.py generate` builds the seven planar-family cells (tree, outer,
serpar, grid, triflip, apol, bipart) into `KGs/synthetic_planar/<cell>/`:

```bash
.venv/bin/python main.py list                        # list cell names
.venv/bin/python main.py generate --cells tree,grid,...
```

The numbered scripts below generate whatever cells/dials they need as part
of running; use `generate` directly only when you want a cell on its own.

## Running the experiments

```bash
bash scripts/run_all.sh
```

runs all eleven experiment scripts in order. See
[scripts/README.md](scripts/README.md) for what each script reproduces and
which ones depend on an earlier script's output.

## Analysis

`notebooks/analysis.ipynb` reads the trained runs and computes the experimental
figures and tables:

```bash
.venv/bin/pip install -r requirements.txt   # adds jupyterlab/ipykernel
.venv/bin/jupyter lab notebooks/analysis.ipynb
```

## Reference results and manuscripts

`results/` contains selected CSV tables exported from the retained manuscript
sources. These are reference values, not new runs of this package. The notebook
reports available run counts; incomplete sweeps cannot establish reproduction
of five-seed results. Full numerical agreement has not been verified.

`KGs/nonplanar/` contains the fixed input for the supplement's matched control:
1,000 entities and 2,994 skeleton edges. The chorded rings in script 04 are a
separate held-out experiment.

`paper/` retains the three most recently modified main sources: `new.tex`,
`new_updated.tex`, and `new_v3.tex`, plus the supplement and additional-results
companion. `new.tex` has the latest recorded edit. These retained drafts are
not asserted to be the exact sources of the local reference PDFs.

```bash
cd paper
bash build_papers.sh new new_updated new_v3 supplementary additional_results
```

This requires LaTeX, `latexmk`, and the `acmart` class. The companion document
preserves additional research results; its exploratory training pipelines are
outside the numbered reproduction scripts.

## Verification

```bash
.venv/bin/python scripts/check.py
```

This trains four small CPU ablations, reloads and evaluates their checkpoints,
and checks the fixed control's structure. It does not rerun the paper's sweeps.
The base margin is 4 for TransE/TransH and 6 for RotatE. The capacity sweep and
road reserved-slot comparison use TransH's historical margin of 0, as specified
by their supplement captions. Keep those protocols separate when comparing runs.
