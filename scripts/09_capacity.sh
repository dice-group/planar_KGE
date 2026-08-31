#!/usr/bin/env bash
# Capacity, coverage, and parameterization -- prose only in the main text,
# numbers read directly from eval_report.json. Two questions: does embedding
# dimension (d in {16,32,64,128,256,512}) or training budget (300 vs 600
# epochs) let TransE/TransH recover on Apollonian, and does full KvsAll
# coverage change the deficit's size on Apollonian/Grid/Flip-triangulation?
# Plus the MuRE ablation: freeze its relation-scaling table to ones, giving
# it TransE's relation map exactly.
#
# The dimension sweep is by far the largest grid in this package (1200
# runs at the defaults below). TransH trains here at margin 0 -- the
# margin-free score it had before dicee gave it one -- which is what this
# grid is comparable against; every other grid uses the per-model margins. JOBS sets how many train at once (default
# 1); the d=512 points are the ones that actually cost GPU memory.
# NUM_CORE is the dataloader workers each run gets.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
JOBS="${JOBS:-1}"
NUM_CORE="${NUM_CORE:-2}"
DEVICE="${DEVICE:-auto}"

echo "== generating cells: apol, grid, triflip =="
"$PY" main.py generate --cells apol,grid,triflip

echo "== dimension x epoch x scoring sweep ($JOBS at a time) =="
"$PY" main.py sweep capacity --params \
    "{\"cells\":[\"apol\",\"grid\",\"triflip\"],
      \"models\":[\"TransE\",\"TransH\",\"ComplEx\",\"RotatE\",\"MuRE\"],
      \"dims\":[16,32,64,128,256,512],\"scorings\":[\"ns50\",\"kva\"],
      \"epochs\":[300,600],\"seeds\":[0,1,2,3,4],\"jobs\": $JOBS,\"device\":\"$DEVICE\"}"

echo "== MuRE frozen-relation-scaling ablation (freeze_relation_scaling) =="
dataset_dir() {
  "$PY" -c "import sys; sys.path.insert(0, 'src'); from patternkg import suite; \
print('KGs/synthetic_planar/' + suite.cell('$1').dir_name)"
}

QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT

for cell in apol grid triflip; do
  dir=$(dataset_dir "$cell")
  printf '%s\t%s\n' "mure_frozen_${cell}" \
    "$PY main.py run --dataset_dir '$dir' --models MuRE --protocol realization \
--freeze_relation_scaling --experiment_dir 'Experiments/mure_frozen_scaling/${cell}' \
--eval_model None --num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
done

"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/mure_frozen_scaling

echo
echo "Done. Results land in Experiments/capacity/cap_<cell>_<model>_... and"
echo "Experiments/mure_frozen_scaling/<cell>/. Table: notebooks/analysis.ipynb, section 6.6"
