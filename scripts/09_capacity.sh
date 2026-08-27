#!/usr/bin/env bash
# Capacity, coverage, and parameterization -- prose only in the main text,
# numbers read directly from eval_report.json. Two questions: does embedding
# dimension (d in {32,64,128,256,512}) or training budget (300 vs 600
# epochs) let TransE/TransH recover on Apollonian, and does full KvsAll
# coverage change the deficit's size on Apollonian/Grid/Flip-triangulation?
# Plus the MuRE ablation: freeze its relation-scaling table to ones, giving
# it TransE's relation map exactly.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"

echo "== generating cells: apol, grid, triflip =="
"$PY" main.py generate --cells apol,grid,triflip

echo "== dimension x epoch x scoring sweep (sequential, single process) =="
"$PY" main.py sweep capacity --params \
    '{"cells":["apol","grid","triflip"],"models":["TransE","TransH","ComplEx","RotatE","MuRE"],
      "dims":[32,64,128,256,512],"scorings":["ns50","kva"],"epochs":[300,600],"seeds":[0,1,2]}'

echo "== MuRE frozen-relation-scaling ablation (freeze_relation_scaling) =="
dataset_dir() {
  "$PY" -c "import sys; sys.path.insert(0, 'src'); from patternkg import suite; \
print('KGs/synthetic_planar/' + suite.cell('$1').dir_name)"
}
for cell in apol grid triflip; do
  dir=$(dataset_dir "$cell")
  "$PY" main.py train --dataset_dir "$dir" --models MuRE --protocol realization \
      --freeze_relation_scaling --experiment_dir "Experiments/mure_frozen_scaling/${cell}" \
      --eval_model None
done

echo
echo "Done. Results land in Experiments/capacity/cap_<cell>_<model>_... and"
echo "Experiments/mure_frozen_scaling/<cell>/. Table: notebooks/analysis.ipynb, section 6.6"
