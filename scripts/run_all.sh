#!/usr/bin/env bash
# Runs every scripts/01..11_*.sh reproduction-checklist experiment's
# generation + training step in order, mirroring the paper's own section
# order (Experimental Observations, then Mechanism and Interventions, then
# Discussion). The scripts run one after another; within each, JOBS (an
# environment variable, default 1) sets how many training runs go at once
# and NUM_CORE how many dataloader workers each gets. Both are inherited
# from here, so `JOBS=6 bash run_all.sh` applies throughout.
set -euo pipefail
cd "$(dirname "$0")"

for n in 01 02 03 04 05 06 07 08 09 10 11; do
    script=$(ls "${n}"_*.sh 2>/dev/null | head -1)
    if [ -z "$script" ]; then
        echo "skip: no script for $n"
        continue
    fi
    echo
    echo "########## $script ##########"
    bash "$script"
done
