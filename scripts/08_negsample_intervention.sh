#!/usr/bin/env bash
# sec:res-negsample, Table tab:negsample -- the reserved-negative-slot
# intervention. One of the fifty negative slots is reserved for the
# query's own opposite entity (--sampling self_only), the rest drawn
# uniformly. Delta is against 01_realization_heatmap.sh's own baseline
# (the paper reuses those numbers directly, no separate uniform-arm
# retrain -- "Baselines are the Hits@1 of Figure fig:heatmap").
#
# KNOWN GAP: the eval-time exclude-self-entity variant ("excluding the
# query's own entity from the candidate set during evaluation, with
# training unchanged") is a different intervention from this one -- an
# evaluator-side filter on the 01 checkpoints, not a training change. Not
# yet wired to a script in this package.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
MODELS="TransE,TransH,RotatE,MuRE,DistMult,ComplEx"
CELLS="tree outer serpar grid triflip apol bipart"

if [ ! -d Experiments/heatmap ]; then
    echo "MISSING: Experiments/heatmap/ -- run 01_realization_heatmap.sh first"
    exit 1
fi

dataset_dir() {
  "$PY" -c "import sys; sys.path.insert(0, 'src'); from patternkg import suite; \
print('KGs/synthetic_planar/' + suite.cell('$1').dir_name)"
}

for cell in $CELLS; do
  dir=$(dataset_dir "$cell")
  for seed in 0 1 2 3 4; do
    out="Experiments/negsample_selfonly/${cell}_s${seed}"
    "$PY" main.py train --dataset_dir "$dir" --models "$MODELS" --protocol realization \
        --sampling self_only --seed "$seed" --experiment_dir "$out" --eval_model None
  done
done

echo
echo "Done. Delta = Experiments/negsample_selfonly/<cell>_s<seed>_<model>'s Hits@1"
echo "minus Experiments/heatmap/<cell>_s<seed>_<model>'s Hits@1, averaged over 5 seeds."
