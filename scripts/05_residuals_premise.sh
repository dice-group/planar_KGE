#!/usr/bin/env bash
# Premise rate P_self, relation norms and residuals on the base cell of
# each family (reuses 01_realization_heatmap.sh's checkpoints, no
# retraining), plus the symmetric-pair sub-experiment: the tree regenerated
# with a symmetric role on 5% of its edges, three labelings -- shared (one
# relation for both directions), directional (an ordinary inverse pair),
# and a frequency-matched coin-flip control.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"

if [ ! -d Experiments/heatmap ]; then
    echo "MISSING: Experiments/heatmap/ -- run 01_realization_heatmap.sh first"
    exit 1
fi

echo "== premise rate / relation-norm / residual =="
"$PY" src/evaluation/bridge_norms.py \
    --families tree,outer,serpar,grid,triflip,apol,bipart \
    --models TransE,TransH,RotatE,MuRE \
    --out Experiments/bridge_norms

echo "== symmetric-pair sub-experiment (tree, 5% symmetric edges) =="
"$PY" main.py dial symmetric --params '{"method":"add","names":["tree"]}'
"$PY" main.py dial symmetric --params '{"method":"split","cells":["tree_sym"],"mode":"directional"}'
"$PY" main.py dial symmetric --params '{"method":"split","cells":["tree_sym"],"mode":"matched"}'

for variant in "sym_variant/tree_sym:shared" "symsplit/tree_sym:directional" "symsplit/tree_sym_matched:coinflip"; do
  dir="KGs/synthetic_planar/${variant%%:*}"
  tag="${variant##*:}"
  [ -d "$dir" ] || { echo "skip: $dir not found (check generator output naming)"; continue; }
  "$PY" main.py train --dataset_dir "$dir" --models TransE --protocol realization \
      --experiment_dir "Experiments/symmetric_pair/${tag}" --eval_model None
done

echo
echo "Done. Expect TransE Hits@1 on the symmetric-role triples: ~0.137 shared,"
echo "~1.000 directional, ~0.098 coin-flip control."
echo "Per-condition readout: notebooks/analysis.ipynb, section 6.2 (premise rate)"
