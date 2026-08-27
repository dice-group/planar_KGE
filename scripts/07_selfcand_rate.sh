#!/usr/bin/env bash
# Figure 4 (The self-candidate rate) -- the self-candidate rate S on the
# base cells of tree/apol/grid/triflip (reuses 01_realization_heatmap.sh's
# checkpoints, no retraining) and on WN18RR (trained here, NegSample and
# KvsAll). The paper uses WN18RR only, not FB15k-237.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
MODELS="TransE,TransH,RotatE,MuRE,DistMult,ComplEx"

if [ ! -d Experiments/heatmap ]; then
    echo "MISSING: Experiments/heatmap/ -- run 01_realization_heatmap.sh first"
    exit 1
fi

echo "== WN18RR: 5 seeds x 2 scorings x 6 models =="
for seed in 0 1 2 3 4; do
  for scoring in NegSample KvsAll; do
    out="Experiments/selfcand_wn18rr/${scoring}_s${seed}"
    "$PY" main.py train --dataset_dir KGs/WN18RR --models "$MODELS" \
        --protocol generalization --scoring_technique "$scoring" \
        --seed "$seed" --experiment_dir "$out" --eval_model None
  done
done

echo
echo "== self-candidate rate S, WN18RR =="
"$PY" src/evaluation/selfcand_realkg.py \
    --runs 'Experiments/selfcand_wn18rr/*' \
    --out Experiments/selfcand_wn18rr/selfcand.json

echo
echo "== self-candidate rate S, synthetic cells =="
"$PY" src/evaluation/mechanism_probes.py self-candidate-ranks --help
echo
echo "mechanism_probes.py needs an explicit --run_dir per checkpoint; see"
echo "--help above. Point it at Experiments/heatmap/{tree,apol,grid,triflip}_s*/."
echo "Figure: notebooks/analysis.ipynb, section 6.4 (self-candidate rate)"
