#!/usr/bin/env bash
# Table 8 (Planar road networks) -- Berlin/Paris/Rome OSM drive networks,
# realization protocol, 6 models, 5 seeds. Plus the symmetric-pair vs
# cyclic-route slice and the reserved-slot intervention on the same cities.
# Raw OSM source is no longer available upstream; this package ships the
# already-extracted KGs/osm_cities/<city>/full_graph.txt directly.
#
# JOBS sets how many runs train at once (default 1). These graphs are much
# larger than the synthetic cells, so each run needs correspondingly more
# GPU memory; raise JOBS only with headroom to spare. NUM_CORE is the
# dataloader workers each run gets.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
JOBS="${JOBS:-1}"
NUM_CORE="${NUM_CORE:-2}"
DEVICE="${DEVICE:-auto}"

echo "== seed 0: Berlin/Paris/Rome x 6 models (printed table) =="
"$PY" main.py sweep realkg_cities --params "{\"jobs\": $JOBS, \"device\": \"$DEVICE\"}"

echo "== seeds 1-4: same grid, explicit seed-suffixed run dirs =="
MODELS=(TransE TransH RotatE MuRE DistMult ComplEx)
CITIES=(berlin paris rome)
QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT
for seed in 1 2 3 4; do
  for city in "${CITIES[@]}"; do
    for model in "${MODELS[@]}"; do
      out="Experiments/realkg_base/${city}_${model}_s${seed}_real"
      printf '%s\t%s\n' "${city}_${model}_s${seed}" \
        "$PY main.py run --dataset_dir 'KGs/osm_cities/${city}' --models $model \
--protocol realization --seed $seed --experiment_dir '$out' --eval_model None \
--num_core $NUM_CORE --device $DEVICE" >> "$QUEUE"
    done
  done
done
"$PY" main.py queue --file "$QUEUE" --jobs "$JOBS" --log_dir Experiments/logs/realkg_seeds

echo "== symmetric-pair vs cyclic-route slice =="
"$PY" src/evaluation/road_symmetry_slice.py --out Experiments/road_symmetry_slice.json

echo "== reserved-negative-slot fix on the road cities =="
"$PY" main.py sweep selfslot_roads --params "{\"seeds\":[0,1,2,3,4],\"jobs\": $JOBS,\"device\":\"$DEVICE\"}"

echo
echo "Done. Table 8, symmetric-pair slice, reserved-slot intervention:"
echo "  notebooks/analysis.ipynb, section 6.7"
