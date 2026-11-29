#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
JOBS="${JOBS:-1}"
NUM_CORE="${NUM_CORE:-2}"
DEVICE="${DEVICE:-auto}"
MODELS="TransE,TransH,RotatE,MuRE,DistMult,ComplEx"
QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT

# Supplement Table 2: the fixed matched nonplanar control.
for seed in 0 1 2 3 4; do
  printf '%s\t%s\n' "nonplanar_s${seed}" \
    "$PY main.py run --dataset_dir KGs/nonplanar --models '$MODELS' \
--protocol realization --seed $seed \
--experiment_dir 'Experiments/nonplanar_discussion/erdos_s${seed}' \
--eval_model None --num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
done
"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/nonplanar_discussion
