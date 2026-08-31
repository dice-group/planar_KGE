#!/usr/bin/env bash
# Table 4 (Generalization to held-out triples) -- three beta-matched
# chorded rings (RingChords, beta = 1995/900/300 at fixed |E|=2994, matched
# vocabulary) isolate beta from density/degree/labeling on the HELD-OUT
# task (protocol generalization). Also generates the beta=1995 cell the
# Discussion section reuses under --protocol realization
# (11_nonplanar_discussion.sh).
#
# JOBS sets how many runs train at once (default 1); NUM_CORE the
# dataloader workers each run gets.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
JOBS="${JOBS:-1}"
NUM_CORE="${NUM_CORE:-2}"
DEVICE="${DEVICE:-auto}"

echo "== generating the r-axis chorded-ring cells (measures beta at each rho) =="
"$PY" main.py dial r_axis

echo "== generating the beta-matched held-out splits from them =="
"$PY" main.py dial r_axis --params '{"method":"dose_splits"}'

QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT

for split_dir in KGs/synthetic_planar/dose_splits/*/; do
  [ -f "${split_dir}train.txt" ] || continue
  name=$(basename "$split_dir")
  for seed in 0 1 2 3 4; do
    out="Experiments/holdout_generalization/${name}_s${seed}"
    printf '%s\t%s\n' "${name}_s${seed}" \
      "$PY main.py run --dataset_dir '$split_dir' \
--models TransE,TransH,RotatE,MuRE,DistMult,ComplEx --protocol generalization \
--seed $seed --experiment_dir '$out' --eval_model None --num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
  done
done

"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/holdout_generalization

echo
echo "Done. Test-split Hits@1 grouped by ring (beta), averaged over its ten"
echo "background-vocabulary points and five seeds: notebooks/analysis.ipynb, section 5.4"
