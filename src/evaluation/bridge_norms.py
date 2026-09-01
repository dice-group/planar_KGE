#!/usr/bin/env python3
"""bridge_norms.py -- decomposes the premise rate P_self = P[||r|| < ||eps||]
into its two sides, on the base cell of each family (the same checkpoints
`01_realization_heatmap.sh` trains, no retraining).

`measure()` reports, per trained checkpoint, in entity-scale units so runs
are comparable:

    median ||r||     the norm of the relation vector each triple uses
    median ||eps||   the residual that triple is left with
    P_self           the fraction of triples with ||r|| < ||eps||

`collect()` aggregates `measure()` over families/models/seeds. Reuses the
measurement helpers of evaluation/closure_measurements.py so the residual
conventions (which dicee tensor is which, per geometry) stay in one place.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for standalone invocation

from evaluation.closure_measurements import (  # noqa: E402
    entity_scale, idx_map, load_state, relation_norms, transport_residuals)
from patternkg import suite  # noqa: E402

KGS = ROOT / "KGs" / "synthetic_planar"
RUNS = ROOT / "Experiments" / "heatmap"

FAMILY_NAME = {"tree": "Tree", "serpar": "Series-parallel", "outer": "Outerplanar",
               "bipart": "Bipartite", "grid": "Grid", "triflip": "Flip-triangulation",
               "apol": "Apollonian"}
FAMILIES = ("tree", "serpar", "outer", "bipart", "grid", "triflip", "apol")


def run_dir(family: str, model: str, seed: int) -> Path:
    return RUNS / f"{family}_s{seed}_{model}"


def graph_path(family: str) -> Path:
    return KGS / suite.cell(family).dir_name / "full_graph.txt"


def read_triples(graph_path: Path, ent: dict, rel: dict) -> torch.Tensor:
    rows = []
    with open(graph_path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            h, r, t = parts
            if h in ent and t in ent and r in rel:
                rows.append((ent[h], rel[r], ent[t]))
    return torch.as_tensor(rows, dtype=torch.long)


def measure(run: Path, graph_path: Path, model: str) -> dict | None:
    """Per-checkpoint medians of ||r|| and ||eps||, both over the entity scale,
    plus the premise rate that pairs them."""
    if not (run / "model.pt").exists() or not graph_path.exists():
        return None
    state = load_state(run)
    ent = idx_map(run / "entity_to_idx.csv")
    rel = idx_map(run / "relation_to_idx.csv")
    triples = read_triples(graph_path, ent, rel)
    if len(triples) == 0:
        return None

    eps = transport_residuals(model, state, triples)
    if eps is None:
        return None
    per_triple_scale, mean_scale = entity_scale(model, state, triples)
    rnorm_by_rel = torch.as_tensor(relation_norms(model, state),
                                   dtype=torch.float32)
    rnorm = rnorm_by_rel[triples[:, 1]]

    eps_rel = (eps / per_triple_scale).numpy()
    rnorm_rel = (rnorm / per_triple_scale).numpy()
    used = sorted({int(i) for i in triples[:, 1]})
    report = run / "eval_report.json"
    h1 = json.load(open(report))["H@1"] if report.exists() else float("nan")
    return dict(
        median_eps=float(np.median(eps_rel)),
        median_rnorm=float(np.median(rnorm_rel)),
        # unweighted over the relation vocabulary, so a few very frequent
        # labels cannot carry the per-triple median on their own
        median_rnorm_unweighted=float(np.median(
            (rnorm_by_rel[used] / mean_scale).numpy())),
        p_self=float((rnorm < eps).float().mean()),
        entity_scale=mean_scale,
        n_triples=int(len(triples)),
        h1=h1,
    )


def collect(families, models, seeds):
    rows = []
    for family in families:
        graph = graph_path(family)
        if not graph.exists():
            print(f"  [skip] no dataset for {family} at {graph}", file=sys.stderr)
            continue
        for model in models:
            per_seed = [m for m in
                        (measure(run_dir(family, model, s), graph, model)
                         for s in seeds) if m]
            if not per_seed:
                continue
            agg = {k: float(np.mean([m[k] for m in per_seed]))
                   for k in per_seed[0]}
            rows.append(dict(family=family, model=model,
                             n_seeds=len(per_seed), **agg))
    return rows


