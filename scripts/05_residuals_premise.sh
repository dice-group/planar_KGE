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

# Supplement Table 19 and the tree coin-flip control in main Table 5.
"$PY" main.py dial symmetric --params '{"method":"add"}'
"$PY" main.py dial symmetric --params '{"method":"split","mode":"directional"}'
"$PY" main.py dial symmetric --params '{"method":"split","cells":["tree_sym"],"mode":"matched"}'
for cell in tree serpar outer bipart grid triflip apol; do
  for variant in shared directional coinflip; do
    models="$MODELS"
    case "$variant" in
      shared) dir="sym_variant/${cell}_sym" ;;
      directional) dir="symsplit/${cell}_sym" ;;
      coinflip)
        [ "$cell" = tree ] || continue
        dir="symsplit_matched/tree_sym"
        models=TransE ;;
    esac
    for seed in 0 1 2 3 4; do
      out="Experiments/symmetric_pair/${cell}_${variant}_s${seed}"
      # Multi-model runs append the model name automatically.
      [ "$variant" != coinflip ] || out="${out}_TransE"
      printf '%s\t%s\n' "${cell}_${variant}_s${seed}" \
        "$PY main.py run --dataset_dir 'KGs/synthetic_planar/$dir' --models '$models' \
--protocol realization --seed $seed --experiment_dir '$out' \
--eval_model None --num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
    done
  done
done
"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/symmetric_pair
