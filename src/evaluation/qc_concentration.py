#!/usr/bin/env python3
"""qc_concentration.py -- put q(C) to work.

Section~\\ref{sec:generation} defines q(C) = |l(C)|, "the number over which the
constraint of Proposition 1 is distributed", and then never uses it again. It is
the natural variable of the bridge: closure spreads a zero-sum condition over
q(C) labels, so small q(C) concentrates that condition onto few relation
vectors, and the extreme case q = 1 (a closed walk on a single label) pins the
vector outright -- the symmetric pair being the length-2 instance.

This script measures q(C) along the fixed-skeleton vocabulary sweep, where the
cycle basis is literally the same set of cycles at every point and only the
labels on them change. It reports, per cell, the distribution of q(C) over a
near-minimal cycle basis, together with the share of basis cycles that carry a
repeated label (mu != 0 possible) -- the cycles that can press a norm down.

The basis is computed ONCE per family: the sweep holds the skeleton fixed, so
recomputing it per vocabulary would burn minutes to get the same cycles back.

Usage:
    .venv/bin/python src/evaluation/qc_concentration.py \\
        [--families apol,grid,bipart,triflip] [--out paper_exp/12_bridge_norms]
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.cycle_basis import near_minimal_basis  # noqa: E402

KGS = ROOT / "KGs" / "synthetic_planar"
FAMILY_NAME = {"apol": "Apollonian", "grid": "Grid", "bipart": "Bipartite",
               "triflip": "Flip-triangulation", "outer": "Outerplanar",
               "serpar": "Series-parallel"}
BASE_CELL = re.compile(r"^nbg\d+$")


def read_triples(path: Path):
    out = []
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3:
                out.append(tuple(parts))
    return out


def skeleton(triples):
    """The simple undirected graph: parallel triples on one entity pair, and
    the antiparallel pairs the inverse pass emits, collapse to one edge."""
    G = nx.Graph()
    for h, _r, t in triples:
        if h != t:
            G.add_edge(h, t)
    return G


def labels_on_edge(triples):
    """{frozenset({h,t}): {relations on that edge, either direction}}"""
    lab = {}
    for h, r, t in triples:
        if h == t:
            continue
        lab.setdefault(frozenset((h, t)), set()).add(r)
    return lab


def q_values(basis, lab):
    """q(C) = |l(C)| per basis cycle, over the labels its edges carry."""
    out = []
    for cyc in basis:
        rels = set()
        for i in range(len(cyc)):
            key = frozenset((cyc[i], cyc[(i + 1) % len(cyc)]))
            rels |= lab.get(key, set())
        out.append(len(rels))
    return np.array(out, dtype=float)


def repeated_label_share(basis, lab):
    """Share of basis cycles on which some label appears on two or more edges.
    These are the cycles whose closure condition can bear on a single relation
    vector rather than spreading over distinct ones."""
    hits = 0
    for cyc in basis:
        c = Counter()
        for i in range(len(cyc)):
            key = frozenset((cyc[i], cyc[(i + 1) % len(cyc)]))
            for r in lab.get(key, set()):
                c[r] += 1
        if c and max(c.values()) >= 2:
            hits += 1
    return hits / len(basis) if basis else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="apol,grid,bipart,triflip")
    ap.add_argument("--out", default="paper_exp/12_bridge_norms")
    ap.add_argument("--rounds", type=int, default=40)
    args = ap.parse_args()

    rows = []
    for family in [f.strip() for f in args.families.split(",")]:
        sweep = KGS / f"load_sweep_{family}"
        cells = sorted(d.name for d in sweep.iterdir()
                       if d.is_dir() and BASE_CELL.match(d.name))
        if not cells:
            continue
        # topology is identical across the sweep; compute the basis once
        first = read_triples(sweep / cells[0] / "full_graph.txt")
        G = skeleton(first)
        print(f"[{family}] basis over |V|={G.number_of_nodes()} "
              f"|E|={G.number_of_edges()} beta={G.number_of_edges() - G.number_of_nodes() + 1} ...",
              flush=True)
        basis = near_minimal_basis(G, rounds=args.rounds)
        lens = np.array([len(c) for c in basis], dtype=float)
        print(f"  {len(basis)} cycles, median length {np.median(lens):.1f}",
              flush=True)

        print(f"  {'|R|':>5s} {'beta/|R|':>9s} {'med q(C)':>9s} {'min':>4s} "
              f"{'q<=2':>6s} {'rep.lab':>8s}")
        for cell in cells:
            man = json.load(open(sweep / cell / "manifest.json"))
            triples = read_triples(sweep / cell / "full_graph.txt")
            lab = labels_on_edge(triples)
            q = q_values(basis, lab)
            beta, n_rel = man["topology"]["beta"], man["realized"]["R_used"]
            row = dict(family=family, cell=cell, beta=beta, n_rel=n_rel,
                       reuse=beta / n_rel,
                       median_q=float(np.median(q)), min_q=int(q.min()),
                       mean_q=float(q.mean()),
                       frac_q_le2=float((q <= 2).mean()),
                       repeated_label_share=repeated_label_share(basis, lab),
                       median_cycle_len=float(np.median(lens)))
            rows.append(row)
            print(f"  {n_rel:5d} {row['reuse']:9.1f} {row['median_q']:9.1f} "
                  f"{row['min_q']:4d} {row['frac_q_le2']:6.2f} "
                  f"{row['repeated_label_share']:8.2f}", flush=True)
        sub = [r for r in rows if r["family"] == family]
        x = [r["reuse"] for r in sub]
        for label, key in (("median q(C)", "median_q"),
                           ("repeated-label share", "repeated_label_share")):
            rho, p = spearmanr(x, [r[key] for r in sub])
            print(f"  Spearman(beta/|R|, {label:22s}) = {rho:+.3f} (p={p:.1e})")

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "qc_concentration.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
