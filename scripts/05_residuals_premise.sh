#!/usr/bin/env bash
# sec:res-residual, Table tab:slack (premise rate P_self) and the
# symmetric-pair sub-experiment (tree regenerated with a symmetric role on
# 5% of its edges, three labelings: shared / directional-split (T5 repair)
# / coin-flip control).
#
# KNOWN GAP: bridge_norms.py's own defaults (--families apol,grid,bipart,triflip
# --models TransE,TransH) compute the norm/residual/P_self relationship
# ALONG the vocabulary sweep (feeding sec:res-dial's "median ||r|| falls at
# every step" sentence), not directly the 7-family x {TransE,TransH,RotatE,MuRE}
# tab:slack table on each family's SINGLE base cell -- that table's exact
# construction (in particular the tree row, which needs no sweep since
# beta=0 throughout) isn't identified in this package yet. This script
# extends bridge_norms.py to all 7 families/4 models on the base-cell
# checkpoints (01_realization_heatmap.sh's own runs, "the same checkpoints,
# no retraining" the paper describes) as the closest available approximation
# -- verify its P_self numbers against Table tab:slack before trusting them.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"

if [ ! -d Experiments/heatmap ]; then
    echo "MISSING: Experiments/heatmap/ -- run 01_realization_heatmap.sh first"
    exit 1
fi

echo "== premise rate / relation-norm / residual (tab:slack, best-effort) =="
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
echo "~1.000 directional, ~0.098 coin-flip control (new_v2.tex sec:res-residual)."
echo "Per-role readout: src/evaluation/dose_response.py sym-variant"
