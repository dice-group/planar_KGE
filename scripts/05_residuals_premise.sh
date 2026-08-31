#!/usr/bin/env bash
# Table 5 -- the symmetric-pair sub-experiment: the tree regenerated with a
# symmetric role on 5% of its edges under three labelings -- shared (one
# relation for both directions), directional (an ordinary inverse pair),
# and a frequency-matched coin-flip control.
#
# The premise rate P_self and the relation-norm/residual readout need no
# training of their own: they are computed from 01_realization_heatmap.sh's
# checkpoints by notebooks/analysis.ipynb, section 6.2, which calls
# evaluation/bridge_norms.py directly.
#
# JOBS sets how many runs train at once (default 1); NUM_CORE the
# dataloader workers each run gets.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
JOBS="${JOBS:-1}"
NUM_CORE="${NUM_CORE:-2}"
DEVICE="${DEVICE:-auto}"

if [ ! -d Experiments/heatmap ]; then
    echo "MISSING: Experiments/heatmap/ -- run 01_realization_heatmap.sh first"
    exit 1
fi

echo "== symmetric-pair sub-experiment (tree, 5% symmetric edges) =="
"$PY" main.py dial symmetric --params '{"method":"add","names":["tree"]}'
"$PY" main.py dial symmetric --params '{"method":"split","cells":["tree_sym"],"mode":"directional"}'
"$PY" main.py dial symmetric --params '{"method":"split","cells":["tree_sym"],"mode":"matched"}'

QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT

for variant in "sym_variant/tree_sym:shared" "symsplit/tree_sym:directional" "symsplit_matched/tree_sym:coinflip"; do
  dir="KGs/synthetic_planar/${variant%%:*}"
  tag="${variant##*:}"
  [ -d "$dir" ] || { echo "skip: $dir not found (check generator output naming)"; continue; }
  printf '%s\t%s\n' "$tag" \
    "$PY main.py run --dataset_dir '$dir' --models TransE --protocol realization \
--experiment_dir 'Experiments/symmetric_pair/${tag}' --eval_model None \
--num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
done

"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/symmetric_pair

echo
echo "Done. Expect TransE Hits@1 on the symmetric-role triples: ~0.137 shared,"
echo "~1.000 directional, ~0.098 coin-flip control."
echo "Per-condition readout, and the premise rate over 01's checkpoints:"
echo "  notebooks/analysis.ipynb, section 6.2"
