#!/usr/bin/env bash
# Figure 4 (The self-candidate rate) -- trains the WN18RR half (NegSample
# and KvsAll, 5 seeds, 6 models). The synthetic half of the figure needs no
# training of its own: the self-candidate rate S on the base cells of
# tree/apol/grid/triflip is computed from 01_realization_heatmap.sh's
# checkpoints. The paper uses WN18RR only, not FB15k-237.
#
# Both halves of the figure, and Supp. Table 1, are computed in
# notebooks/analysis.ipynb, section 6.4, which calls
# evaluation/mechanism_probes.py and evaluation/selfcand_realkg.py
# directly.
#
# JOBS sets how many runs train at once (default 1). WN18RR is far larger
# than any synthetic cell, so each run needs correspondingly more GPU
# memory. NUM_CORE is the dataloader workers each run gets.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
JOBS="${JOBS:-1}"
NUM_CORE="${NUM_CORE:-2}"
DEVICE="${DEVICE:-auto}"
MODELS="TransE,TransH,RotatE,MuRE,DistMult,ComplEx"

if [ ! -d Experiments/heatmap ]; then
    echo "MISSING: Experiments/heatmap/ -- run 01_realization_heatmap.sh first"
    exit 1
fi

QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT

for seed in 0 1 2 3 4; do
  for scoring in NegSample KvsAll; do
    out="Experiments/selfcand_wn18rr/${scoring}_s${seed}"
    printf '%s\t%s\n' "${scoring}_s${seed}" \
      "$PY main.py run --dataset_dir KGs/WN18RR --models '$MODELS' \
--protocol generalization --scoring_technique $scoring \
--seed $seed --experiment_dir '$out' --eval_model None --num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
  done
done

"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/selfcand_wn18rr

echo
echo "Done. Figure 4 and Supp. Table 1: notebooks/analysis.ipynb, section 6.4"
