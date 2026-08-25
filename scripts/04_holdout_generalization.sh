#!/usr/bin/env bash
# sec:res-holdout, Table tab:betamatched -- three beta-matched chorded rings
# (RingChords, beta = 1995/900/300 at fixed |E|=2994, matched vocabulary)
# isolate beta from density/degree/labeling on the HELD-OUT task (protocol
# generalization). Also generates the beta=1995 cell the Discussion section
# reuses under --protocol realization (11_nonplanar_discussion.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"

echo "== generating the r-axis chorded-ring cells (measures beta at each rho) =="
"$PY" main.py dial r_axis

echo "== generating the beta-matched held-out splits from them =="
"$PY" main.py dial r_axis --params '{"method":"dose_splits"}'

for split_dir in KGs/synthetic_planar/dose_splits/*/; do
  [ -f "${split_dir}train.txt" ] || continue
  name=$(basename "$split_dir")
  for seed in 0 1 2 3 4; do
    out="Experiments/holdout_generalization/${name}_s${seed}"
    "$PY" main.py train --dataset_dir "$split_dir" \
        --models TransE,TransH,RotatE,MuRE,DistMult,ComplEx --protocol generalization \
        --seed "$seed" --experiment_dir "$out" --eval_model None
  done
done

echo
echo "Done. Read the Test-split Hits@1 (protocol generalization) from each"
echo "eval_report.json, grouped by ring (beta) and averaged over its ten"
echo "background-vocabulary points and five seeds."
