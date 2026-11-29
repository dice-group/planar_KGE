#!/usr/bin/env bash
# Supplement Tables 3, 16–18: capacity and parameter ablations.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
JOBS="${JOBS:-1}"
NUM_CORE="${NUM_CORE:-2}"
DEVICE="${DEVICE:-auto}"

echo "== generating cells: apol, grid, triflip =="
"$PY" main.py generate --cells tree,serpar,outer,bipart,apol,grid,triflip

echo "== dimension x epoch x scoring sweep ($JOBS at a time) =="
"$PY" main.py sweep capacity --params \
    "{\"cells\":[\"apol\",\"grid\",\"triflip\"],
      \"models\":[\"TransE\",\"TransH\",\"ComplEx\",\"RotatE\",\"MuRE\"],
      \"dims\":[16,32,64,128,256,512],\"scorings\":[\"ns50\",\"kva\"],
      \"epochs\":[300,600],\"seeds\":[0,1,2,3,4],\"jobs\": $JOBS,\"device\":\"$DEVICE\"}"

dataset_dir() {
  "$PY" -c "import sys; sys.path.insert(0, 'src'); from patternkg import suite; print('KGs/synthetic_planar/' + suite.cell('$1').dir_name)"
}
QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT
for cell in tree serpar outer bipart grid triflip apol; do
  dir=$(dataset_dir "$cell")
  for seed in 0 1 2 3 4; do
    for arm in full_bias zero_bias tied_bias frozen_normal; do
      model=MuRE
      flags="--freeze_relation_scaling"
      case "$arm" in
        zero_bias) flags="$flags --zero_entity_bias" ;;
        tied_bias) flags="$flags --tie_entity_bias" ;;
        frozen_normal) model=TransH; flags="--freeze_transh_normal --margin 4" ;;
      esac
      printf '%s\t%s\n' "${cell}_${arm}_s${seed}" \
        "$PY main.py run --dataset_dir '$dir' --models $model --protocol realization \
$flags --seed $seed --experiment_dir 'Experiments/parameter_ablations/${cell}_${arm}_s${seed}' \
--eval_model None --num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
    done
  done
done
"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/parameter_ablations
