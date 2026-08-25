#!/usr/bin/env bash
# sec:res-dose, Figure fig:dose (fig1_seedavg_load_response_h1.pdf) -- does
# Train Hits@1 fall monotonically with the reuse index beta/|R| when only
# the background-vocabulary size varies (skeleton, seed, beta, edge set all
# held fixed)? Bipartite, Grid, Flip-triangulation, Apollonian only (the
# four skeletons Figure 1 plots) -- not the other three families.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"

echo "== generating vocabulary sweeps for bipart, grid, triflip, apol =="
"$PY" main.py dial vocab_sweep --params \
    '{"family":"planar_bipartite","family_kwargs":{"n":1000},"tag":"bipart","label_seeds":[0]}'
"$PY" main.py dial vocab_sweep --params \
    '{"family":"grid","family_kwargs":{"rows":32,"cols":32},"tag":"grid","label_seeds":[0]}'
"$PY" main.py dial vocab_sweep --params \
    '{"family":"triangulated_flip","family_kwargs":{"n":1000,"flips_per_edge":10},"tag":"triflip","label_seeds":[0]}'
"$PY" main.py dial vocab_sweep --params \
    '{"family":"apollonian","family_kwargs":{"n":1000},"tag":"apol","label_seeds":[0]}'

echo "== training (sequential, single process) =="
"$PY" main.py sweep load_sweep

echo
echo "Done. Results land in Experiments/nr50_e300/load_sweep_<tag>_*."
echo "Plot: src/evaluation/dose_response.py"
