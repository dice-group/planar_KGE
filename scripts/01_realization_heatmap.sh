#!/usr/bin/env bash
# Figure 1 (Realization across the planar families) -- realization Hits@1
# for 6 models on the base cell of each of the 7 planar families, 5 seeds
# each: 7 x 6 x 5 = 210 runs at the base config (d=32, e=300, nr=50,
# NegSample). Table 2 lists exactly these 7 families.
#
# Sequential: one (cell, model, seed) at a time via main.py train. This is
# reproducibility infrastructure, not a throughput-optimized runner -- if
# you want parallelism, drive main.py train yourself with your own
# scheduling; nothing here assumes it.
#
# margin=4 forced on every distance-based model (TransE/TransH/RotatE/MuRE)
# via --dicee_args, overriding each model's own default (see
# kge_models/models.py's _DEFAULT_MARGIN). Silently ignored by
# DistMult/ComplEx (no margin concept). Matched-margin arm, not the
# paper's own per-model-default arm.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"

CELLS="tree outer serpar grid triflip apol bipart"
MODELS="TransE,TransH,RotatE,MuRE,DistMult,ComplEx"

echo "== generating cells: $CELLS =="
"$PY" main.py generate --cells "$(echo $CELLS | tr ' ' ',')"

dataset_dir() {  # resolve a cell name to its generated KGs/ path (dir_name
                 # encodes each family's fixed knob, e.g. grid_r32_c32)
  "$PY" -c "import sys; sys.path.insert(0, 'src'); from patternkg import suite; \
print('KGs/synthetic_planar/' + suite.cell('$1').dir_name)"
}

for cell in $CELLS; do
  dir=$(dataset_dir "$cell")
  for seed in 0 1 2 3 4; do
    out="Experiments/heatmap/${cell}_s${seed}"
    "$PY" main.py train --dataset_dir "$dir" \
        --models "$MODELS" --protocol realization \
        --seed "$seed" --experiment_dir "$out" --eval_model None \
        --dicee_args '{"margin": 4}'
  done
done

echo
echo "Done. Each run's eval_report.json is under Experiments/heatmap/<cell>_s<seed>_<model>/."
echo "Aggregate to the mean-over-5-seeds heatmap: notebooks/analysis.ipynb, section 5.1 (or read eval_report.json directly)."
