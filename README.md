# Evaluation of KGE Algorithms Using Planar Graphs

This is the reproduction package for "Knowledge Graph Embeddings Under Planar
Structural Constraints: A Controlled Study" and its additional results. The
paper and supplement PDFs aren't included in this repo.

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

`notebooks/analysis.ipynb` reads the trained runs and reproduces every
figure/table in the paper's own section order:

```bash
.venv/bin/pip install -r requirements.txt   # adds jupyterlab/ipykernel
.venv/bin/jupyter lab notebooks/analysis.ipynb
```
