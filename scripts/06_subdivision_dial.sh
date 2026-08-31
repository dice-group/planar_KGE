#!/usr/bin/env bash
# Table 6 (Distinct relations per cycle) -- distinct relations per cycle,
# q(C). Two subdivision dials that both lengthen every cycle by (k+1)=4
# (k=3, the only k the main text reports) but differ in labeling: "diverse"
# (fresh labels on new edges, q(C) rises) against "reuse" (new edges
# inherit the source edge's label, q(C) flat). Apollonian and Outerplanar
# only.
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

# k=0 is the unsubdivided base the reuse arm re-labels from, so the diverse
# arm has to write it even though only k=3 is trained.
echo "== generating the diverse dial (apol, outer; k=0 and k=3, one label seed) =="
"$PY" main.py dial subdivision --params \
    '{"mode":"diverse","bases":["apol","outer"],"sub_ks":[0,3],"label_seeds":[0]}'

echo "== generating the reuse dial (apol, outer; k=3, one label seed) =="
"$PY" main.py dial subdivision --params \
    '{"mode":"reuse","bases":["apol","outer"],"sub_ks":[3],"label_seeds":[0]}'

QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT

for base in apol outer; do
  # the two dials name their k=3 cell differently: girth_dial/<base>_k3
  # against subdiv_reuse/<base>_rk3
  for arm in "diverse:girth_dial/${base}_k3" "reuse:subdiv_reuse/${base}_rk3"; do
    tag="${arm%%:*}"
    dir="KGs/synthetic_planar/${arm##*:}"
    for seed in 0 1 2 3 4; do
      out="Experiments/subdivision_dial/${tag}_${base}_k3_s${seed}"
      printf '%s\t%s\n' "${tag}_${base}_s${seed}" \
        "$PY main.py run --dataset_dir '$dir' --models '$MODELS' --protocol realization \
--seed $seed --experiment_dir '$out' --eval_model None --num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
    done
  done
done

"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/subdivision_dial

echo
echo "Done. Table 6 (Hits@1, q(C), norm, residual, P_self, diverse vs reuse):"
echo "  notebooks/analysis.ipynb, section 6.3 (distinct relations per cycle)"
