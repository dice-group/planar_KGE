#!/usr/bin/env bash
# Table 6 (Distinct relations per cycle) -- distinct relations per cycle,
# q(C). Two subdivision dials that both lengthen every cycle by (k+1)=4
# (k=3, the only k the main text reports) but differ in labeling: "diverse"
# (fresh labels on new edges, q(C) rises) against "reuse" (new edges
# inherit the source edge's label, q(C) flat). Apollonian and Outerplanar
# only.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
MODELS="TransE,TransH,RotatE,MuRE,DistMult,ComplEx"

echo "== generating the diverse dial (apol, outer; k=3, one label seed) =="
"$PY" main.py dial subdivision --params \
    '{"mode":"diverse","bases":["apol","outer"],"sub_ks":[3],"label_seeds":[0]}'

echo "== generating the reuse dial (apol, outer; k=3, one label seed) =="
"$PY" main.py dial subdivision --params \
    '{"mode":"reuse","bases":["apol","outer"],"sub_ks":[3],"label_seeds":[0]}'

for base in apol outer; do
  diverse_dir="KGs/synthetic_planar/girth_dial/${base}_k3"
  reuse_dir="KGs/synthetic_planar/subdiv_reuse/${base}_k3"
  for seed in 0 1 2 3 4; do
    "$PY" main.py train --dataset_dir "$diverse_dir" --models "$MODELS" --protocol realization \
        --seed "$seed" --experiment_dir "Experiments/subdivision_dial/diverse_${base}_k3_s${seed}" \
        --eval_model None
    "$PY" main.py train --dataset_dir "$reuse_dir" --models "$MODELS" --protocol realization \
        --seed "$seed" --experiment_dir "Experiments/subdivision_dial/reuse_${base}_k3_s${seed}" \
        --eval_model None
  done
done

echo
echo "Done. Table 6 (Hits@1, q(C), norm, residual, P_self, diverse vs reuse):"
echo "  notebooks/analysis.ipynb, section 6.3 (distinct relations per cycle)"
