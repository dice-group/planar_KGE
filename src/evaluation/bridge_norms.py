#!/usr/bin/env python3
"""bridge_norms.py -- the measurement that connects Proposition 1 to Lemma 2.

The paper asserts (introduction, paragraph 3) that among the relation maps only
the additive one "couples a relation's norm to the residuals the walk carries",
and then measures the *conjunction* ||r|| < ||eps|| (the premise rate) without
ever decomposing it. This script decomposes it, along the one sweep where
everything else is held fixed: the fixed-skeleton vocabulary sweep of
`load_sweep_<family>/nbg*`, where the skeleton, edge set, seed and beta are
constant and only the background vocabulary size varies.

Per trained checkpoint it reports, in entity-scale units so runs are
comparable:

    median ||r||     the norm of the relation vector each triple uses
    median ||eps||   the residual that triple is left with
    P_self           the fraction of triples with ||r|| < ||eps||

The prediction the bridge needs is specific and falsifiable: as the reuse index
beta/|R| rises, ||r|| falls while ||eps|| stays flat. If instead ||eps|| rises
to meet a flat ||r||, the premise rate still climbs and the paper's ranking
results are untouched, but the stated mechanism -- cyclic constraints pressing
relation norms down -- is not what produced it.

Reuses the measurement helpers of evaluation/closure_measurements.py so the
residual conventions (which dicee tensor is which, per geometry) stay in
one place.

Usage:
    .venv/bin/python src/evaluation/bridge_norms.py \
        [--families apol,grid,bipart,triflip] [--models TransE,TransH] \
        [--out paper_exp/12_bridge_norms]
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for standalone invocation

from evaluation.closure_measurements import (  # noqa: E402
    entity_scale, idx_map, load_state, relation_norms, transport_residuals)

KGS = ROOT / "KGs" / "synthetic_planar"
RUNS = ROOT / "Experiments" / "nr50_e300"

FAMILY_NAME = {"apol": "Apollonian", "grid": "Grid", "bipart": "Bipartite",
               "triflip": "Flip-triangulation", "outer": "Outerplanar",
               "serpar": "Series-parallel"}
# Only the pool-free, single-point cells: the `_s1`/`_s2` suffixes are extra
# LABEL seeds of the same vocabulary size, a different axis from the five
# TRAINING seeds this sweep averages over, and mixing them would double-count
# some vocabulary sizes and not others.
BASE_CELL = re.compile(r"^nbg\d+$")


def run_dir(family: str, cell: str, model: str, seed: int) -> Path:
    suffix = "" if seed == 0 else f"_seed{seed}"
    return RUNS / f"load_sweep_{family}_{cell}_{model}{suffix}_nr050_e300_real"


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
    if not (run / "model.pt").exists():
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
        sweep = KGS / f"load_sweep_{family}"
        if not sweep.exists():
            print(f"  [skip] no sweep dir for {family}", file=sys.stderr)
            continue
        cells = sorted(d.name for d in sweep.iterdir()
                       if d.is_dir() and BASE_CELL.match(d.name))
        for cell in cells:
            manifest = json.load(open(sweep / cell / "manifest.json"))
            beta = manifest["topology"]["beta"]
            n_rel = manifest["realized"]["R_used"]
            graph = sweep / cell / "full_graph.txt"
            for model in models:
                per_seed = [m for m in
                            (measure(run_dir(family, cell, model, s), graph, model)
                             for s in seeds) if m]
                if not per_seed:
                    continue
                agg = {k: float(np.mean([m[k] for m in per_seed]))
                       for k in per_seed[0]}
                rows.append(dict(
                    family=family, cell=cell, model=model,
                    beta=beta, n_rel=n_rel,
                    reuse=beta / n_rel,
                    edges_per_rel=manifest["realized"]["m"] / n_rel,
                    delta=manifest.get("violations", {}).get("delta_unavoidable"),
                    n_seeds=len(per_seed), **agg))
    return rows


def report(rows, models):
    for model in models:
        for family in dict.fromkeys(r["family"] for r in rows):
            sub = sorted((r for r in rows
                          if r["model"] == model and r["family"] == family),
                         key=lambda r: r["reuse"])
            if len(sub) < 3:
                continue
            print(f"\n=== {FAMILY_NAME.get(family, family)} / {model} "
                  f"(beta={sub[0]['beta']}, {len(sub)} vocabularies, "
                  f"{sub[0]['n_seeds']} seeds) ===")
            print(f"{'|R|':>5s} {'beta/|R|':>9s} {'||r||':>8s} {'||eps||':>8s} "
                  f"{'r/eps':>7s} {'P_self':>7s} {'H@1':>7s}")
            for r in sub:
                print(f"{r['n_rel']:5d} {r['reuse']:9.1f} {r['median_rnorm']:8.3f} "
                      f"{r['median_eps']:8.3f} "
                      f"{r['median_rnorm'] / r['median_eps']:7.2f} "
                      f"{r['p_self']:7.3f} {r['h1']:7.3f}")
            x = [r["reuse"] for r in sub]
            for label, key in (("||r||", "median_rnorm"), ("||eps||", "median_eps"),
                               ("P_self", "p_self"), ("H@1", "h1")):
                rho, p = spearmanr(x, [r[key] for r in sub])
                print(f"  Spearman(beta/|R|, {label:7s}) = {rho:+.3f}  (p={p:.1e})")


def figure(rows, out_dir: Path, model: str = "TransE"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = [f for f in dict.fromkeys(r["family"] for r in rows)
            if sum(1 for r in rows if r["family"] == f and r["model"] == model) >= 3]
    fig, axes = plt.subplots(1, len(fams), figsize=(3.1 * len(fams), 2.9),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, family in zip(axes, fams):
        sub = sorted((r for r in rows
                      if r["model"] == model and r["family"] == family),
                     key=lambda r: r["reuse"])
        x = [r["reuse"] for r in sub]
        ax.plot(x, [r["median_rnorm"] for r in sub], "o-", color="#c1121f",
                label=r"median $\|\mathbf{r}\|$", markersize=3.5)
        ax.plot(x, [r["median_eps"] for r in sub], "s-", color="#264653",
                label=r"median $\|\varepsilon_e\|$", markersize=3.5)
        ax.set_xscale("log")
        ax.set_title(FAMILY_NAME.get(family, family), fontsize=9)
        ax.set_xlabel(r"reuse index $\beta/|\mathcal{R}|$", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, linewidth=0.5)
    axes[0].set_ylabel("entity-scale units", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_bridge_norms_{model}.{ext}", dpi=200,
                    bbox_inches="tight")
    print(f"\nfigure -> {out_dir / f'fig_bridge_norms_{model}.pdf'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="apol,grid,bipart,triflip")
    ap.add_argument("--models", default="TransE,TransH")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out", default="paper_exp/12_bridge_norms")
    args = ap.parse_args()

    families = [f.strip() for f in args.families.split(",")]
    models = [m.strip() for m in args.models.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    rows = collect(families, models, seeds)
    if not rows:
        raise SystemExit("no checkpoints matched")
    report(rows, models)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "bridge_norms.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} rows -> {csv_path}")
    for model in models:
        figure(rows, out_dir, model)


if __name__ == "__main__":
    main()
