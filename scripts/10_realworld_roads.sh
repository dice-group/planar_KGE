#!/usr/bin/env bash
# sec:res-roads, Table tab:cities -- Berlin/Paris/Rome OSM drive networks,
# realization protocol, 6 models, 5 seeds. Plus the symmetric-pair vs
# cyclic-route slice and the reserved-slot intervention on the same cities.
# Raw OSM source is no longer available upstream; this package ships the
# already-extracted KGs/osm_cities/<city>/full_graph.txt directly.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"

echo "== seed 0: Berlin/Paris/Rome x 6 models (printed table) =="
"$PY" main.py sweep realkg_cities

echo "== seeds 1-4: same grid, explicit seed-suffixed run dirs =="
MODELS=(TransE TransH RotatE MuRE DistMult ComplEx)
CITIES=(berlin paris rome)
for seed in 1 2 3 4; do
  for city in "${CITIES[@]}"; do
    for model in "${MODELS[@]}"; do
      out="Experiments/realkg_base/${city}_${model}_s${seed}_real"
      "$PY" main.py train --dataset_dir "KGs/osm_cities/${city}" --models "$model" \
          --protocol realization --seed "$seed" --experiment_dir "$out" --eval_model None
    done
  done
done

echo "== symmetric-pair vs cyclic-route slice =="
"$PY" src/evaluation/road_symmetry_slice.py --out Experiments/road_symmetry_slice.json

echo "== reserved-negative-slot fix on the road cities =="
echo "Sequential, single process -- do NOT parallelize (see sweeps.SelfslotRoadsTrainer's docstring)."
"$PY" main.py sweep selfslot_roads --params '{"seeds":[0,1,2,3,4]}'

echo
echo "Done. Seed-0 summary: Experiments/realkg_base/realkg_base_summary.json"
echo "(cross-seed aggregation is manual -- read eval_report.json per run)."
