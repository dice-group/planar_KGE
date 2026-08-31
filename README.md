# Evaluation of KGE Algorithms Using Planar Graphs

Reproduction package for "Knowledge Graph Embeddings Under Planar Structural
Constraints: A Controlled Study" and its additional results, shipped as PDFs
at the repo root.

## Installation and environment setup

```bash
bash scripts/00_setup_env.sh
.venv/bin/python main.py list
```

Creates a `.venv` (Python 3.11) and installs `requirements.txt`, including
`dicee`, which training runs on. It is pinned to one exact `develop` commit
(`66a7e61`) for its `--margin` flag; see `docs/EXPERIMENTS.md`.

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

`notebooks/analysis.ipynb` reads the trained runs and reproduces every
figure/table in the paper's own section order:

```bash
.venv/bin/pip install -r requirements.txt   # adds jupyterlab/ipykernel
.venv/bin/jupyter lab notebooks/analysis.ipynb
```
