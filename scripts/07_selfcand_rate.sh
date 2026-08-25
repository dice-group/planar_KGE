#!/usr/bin/env bash
# sec:res-rankone, Figure fig:selfcand -- the self-candidate rate S on the
# base cells of tree/apol/grid/triflip (reuses 01_realization_heatmap.sh's
# checkpoints, no retraining) and on WN18RR (trained here, NegSample and
# KvsAll). new_v2.tex uses WN18RR only, not FB15k-237.
#
# KNOWN GAP: the held-out-triples self-candidate check (230 triples per
# family, drawn from top/bottom terciles of edge participation in a cycle
# basis) has no identified generator/selection script in this package.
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
echo "== self-candidate rate S =="
"$PY" src/evaluation/mechanism_probes.py self-candidate-ranks --help
echo
echo "mechanism_probes.py needs an explicit --run_dir per checkpoint; see"
echo "--help above. Point it at Experiments/heatmap/{tree,apol,grid,triflip}_s*/"
echo "for the synthetic side and Experiments/selfcand_wn18rr/*/ for WN18RR."
echo "Figure: src/evaluation/selfcand_figures.py"
