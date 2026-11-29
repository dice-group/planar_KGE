#!/usr/bin/env bash
# Main Table 6 and supplement Table 12: diverse/reuse subdivision, k=1,2,3.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
JOBS="${JOBS:-1}"
NUM_CORE="${NUM_CORE:-2}"
DEVICE="${DEVICE:-auto}"
MODELS="TransE,TransH,RotatE,MuRE,DistMult,ComplEx"

# The reuse dial reads the diverse k=0 base.
"$PY" main.py dial subdivision --params \
    '{"mode":"diverse","bases":["apol","outer"],"sub_ks":[0,1,2,3],"label_seeds":[0]}'


"$PY" main.py dial subdivision --params \
    '{"mode":"reuse","bases":["apol","outer"],"sub_ks":[1,2,3],"label_seeds":[0]}'

QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT

for base in apol outer; do
  for k in 1 2 3; do
  for arm in "diverse:girth_dial/${base}_k${k}" "reuse:subdiv_reuse/${base}_rk${k}"; do
    tag="${arm%%:*}"
    dir="KGs/synthetic_planar/${arm##*:}"
    for seed in 0 1 2 3 4; do
      out="Experiments/subdivision_dial/${tag}_${base}_k${k}_s${seed}"
      printf '%s\t%s\n' "${tag}_${base}_k${k}_s${seed}" \
        "$PY main.py run --dataset_dir '$dir' --models '$MODELS' --protocol realization \
--seed $seed --experiment_dir '$out' --eval_model None --num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
    done
  done
  done
done

"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/subdivision_dial

echo
echo "Done. Table 6 (Hits@1, q(C), norm, residual, P_self, diverse vs reuse):"
echo "  notebooks/analysis.ipynb, section 6.3 (distinct relations per cycle)"
