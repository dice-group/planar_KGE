#!/usr/bin/env bash
# Table 7 (Intervening on the negative sampler) -- the reserved-negative-
# slot intervention. One of the fifty negative slots is reserved for the
# query's own opposite entity (--sampling self_only), the rest drawn
# uniformly. Delta is against 01_realization_heatmap.sh's own baseline
# (Figure 1's own Hits@1), no separate uniform-arm retrain.
#
# JOBS sets how many runs train at once (default 1); NUM_CORE the
# dataloader workers each run gets.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
JOBS="${JOBS:-1}"
NUM_CORE="${NUM_CORE:-2}"
DEVICE="${DEVICE:-auto}"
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

QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT

for cell in $CELLS; do
  dir=$(dataset_dir "$cell")
  for seed in 0 1 2 3 4; do
    out="Experiments/negsample_selfonly/${cell}_s${seed}"
    printf '%s\t%s\n' "${cell}_s${seed}" \
      "$PY main.py run --dataset_dir '$dir' --models '$MODELS' --protocol realization \
--sampling self_only --seed $seed --experiment_dir '$out' --eval_model None \
--num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
  done
done

"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/negsample_selfonly

echo
echo "Done. Delta table: notebooks/analysis.ipynb, section 6.5 (negative sampler)"
