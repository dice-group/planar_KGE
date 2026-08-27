#!/usr/bin/env python3
"""discover_cells(): (suite, cell, dataset_dir, run_prefix) for every
primary-seed load-sweep cell -- `exp_runner.sweeps.LoadSweepTrainer`'s own
cell enumeration (02_dose_response.sh), run dir for a model is
EXP / f'{run_prefix}_{model}_real'.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KGS = ROOT / "KGs" / "synthetic_planar"

LOAD_TAGS = ("outer", "apol", "serpar", "grid", "bipart", "triflip")


def discover_cells():
    cells = []
    for tag in LOAD_TAGS:
        base = KGS / f"load_sweep_{tag}"
        for d in sorted(base.glob("nbg*")):
            if "_s" in d.name:          # label-seed replicas: excluded here
                continue
            cells.append((f"load_{tag}", d.name, d, f"load_sweep_{tag}_{d.name}"))
    return cells
