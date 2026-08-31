#!/usr/bin/env bash
# Discussion -- the matched non-planar control: the SAME
# beta=1995 chorded-ring cells 04_holdout_generalization.sh generates
# (matched to Apollonian in |V|=1000, |E|=2994, beta=1995, no symmetric
# pairs), here trained under --protocol realization instead of
# generalization. Expects TransE ~0.047 and TransH ~0.037 against
# ~0.90-1.00 for the other four models.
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

echo "== generating the beta=1995 chorded rings (shared with 04) =="
"$PY" main.py dial r_axis
"$PY" main.py dial r_axis --params '{"method":"dose_splits"}'

QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT

for ring_dir in KGs/synthetic_planar/dose_splits/ring_b1995_*/; do
  [ -f "${ring_dir}full_graph.txt" ] || continue
  name=$(basename "$ring_dir")
  for seed in 0 1 2 3 4; do
    out="Experiments/nonplanar_discussion/${name}_s${seed}"
    printf '%s\t%s\n' "${name}_s${seed}" \
      "$PY main.py run --dataset_dir '$ring_dir' --models '$MODELS' \
--protocol realization --seed $seed \
--experiment_dir '$out' --eval_model None --num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
  done
done

"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/nonplanar_discussion

echo
echo "Done. Mean over the 10 vocabulary points x 5 seeds, same convention as"
echo "Table 4 (04_holdout_generalization.sh): notebooks/analysis.ipynb, section 7"
