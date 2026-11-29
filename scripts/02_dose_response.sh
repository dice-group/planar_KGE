#!/usr/bin/env bash
# Figure 2 (Relation reuse within a fixed skeleton) -- does Train Hits@1
# fall monotonically with the reuse index beta/|R| when only the
# background-vocabulary size varies (skeleton, seed, beta, edge set all
# held fixed)? Bipartite, Grid, Flip-triangulation, Apollonian only -- not
# the other three families.
#
# JOBS sets how many runs train at once (default 1).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
JOBS="${JOBS:-1}"
DEVICE="${DEVICE:-auto}"

echo "== generating vocabulary sweeps for bipart, grid, triflip, apol =="
"$PY" main.py dial vocab_sweep --params \
    '{"family":"planar_bipartite","family_kwargs":{"n":1000},"tag":"bipart","label_seeds":[0]}'
"$PY" main.py dial vocab_sweep --params \
    '{"family":"grid","family_kwargs":{"rows":32,"cols":32},"tag":"grid","label_seeds":[0]}'
"$PY" main.py dial vocab_sweep --params \
    '{"family":"triangulated_flip","family_kwargs":{"n":1000,"flips_per_edge":10},"tag":"triflip","label_seeds":[0]}'
"$PY" main.py dial vocab_sweep --params \
    '{"family":"apollonian","family_kwargs":{"n":1000},"tag":"apol","label_seeds":[0]}'

echo "== training ($JOBS at a time) =="
"$PY" main.py sweep load_sweep --params "{\"tags\":[\"bipart\",\"grid\",\"triflip\",\"apol\"], \"jobs\": $JOBS, \"device\": \"$DEVICE\"}"

echo
echo "Done. Results land in Experiments/load_sweep_<tag>_<cell>_<model>_nr050_e300_real/."
echo "Plot: notebooks/analysis.ipynb, section 5.2"
