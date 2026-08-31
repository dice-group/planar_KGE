#!/usr/bin/env bash
# Figure 1 (Realization across the planar families) -- realization Hits@1
# for 6 models on the base cell of each of the 7 planar families, 5 seeds
# each: 7 x 6 x 5 = 210 runs at the base config (d=32, e=300, nr=50,
# NegSample). Table 2 lists exactly these 7 families.
#
# Margins come from each model's own default (TransE 4, TransH 4,
# RotatE 6) rather than one value shared across the roster; MuRE,
# DistMult and ComplEx carry no margin term in their score at all.
#
# JOBS sets how many runs train at once (default 1). They share one GPU,
# so raising it trades memory headroom for wall time. NUM_CORE is the
# dataloader workers each run gets.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
JOBS="${JOBS:-1}"
NUM_CORE="${NUM_CORE:-2}"
DEVICE="${DEVICE:-auto}"

CELLS="tree outer serpar grid triflip apol bipart"
MODELS="TransE,TransH,RotatE,MuRE,DistMult,ComplEx"

echo "== generating cells: $CELLS =="
"$PY" main.py generate --cells "$(echo $CELLS | tr ' ' ',')"

dataset_dir() {  # resolve a cell name to its generated KGs/ path (dir_name
                 # encodes each family's fixed knob, e.g. grid_r32_c32)
  "$PY" -c "import sys; sys.path.insert(0, 'src'); from patternkg import suite; \
print('KGs/synthetic_planar/' + suite.cell('$1').dir_name)"
}

QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT

for cell in $CELLS; do
  dir=$(dataset_dir "$cell")
  for seed in 0 1 2 3 4; do
    out="Experiments/heatmap/${cell}_s${seed}"
    printf '%s\t%s\n' "${cell}_s${seed}" \
      "$PY main.py run --dataset_dir '$dir' --models '$MODELS' --protocol realization \
--seed $seed --experiment_dir '$out' --eval_model None --num_core $NUM_CORE --device $DEVICE" \
      >> "$QUEUE"
  done
done

"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/heatmap

echo
echo "Done. Each run's eval_report.json is under Experiments/heatmap/<cell>_s<seed>_<model>/."
echo "Aggregate to the mean-over-5-seeds heatmap: notebooks/analysis.ipynb, section 5.1 (or read eval_report.json directly)."
