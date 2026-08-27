#!/usr/bin/env python3
"""qc_concentration.py -- q(C), the distinct relations per cycle, on the two
subdivision-dial datasets (k=3, apol/outer). Reports per-cell the
distribution of q(C) over a near-minimal cycle basis, plus the share of
basis cycles carrying a repeated label (mu != 0 possible -- the cycles that
can press a norm down). Structural only, no trained checkpoint needed.

Datasets live under KGs/synthetic_planar/{girth_dial,subdiv_reuse}/<base>_k3/
(06_subdivision_dial.sh's own naming). `measure(dial, base)` is the
per-cell entry point.
"""
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.cycle_basis import near_minimal_basis  # noqa: E402

KGS = ROOT / "KGs" / "synthetic_planar"
BASE_NAME = {"apol": "Apollonian", "outer": "Outerplanar"}


def dataset_path(dial: str, base: str) -> Path:
    sub = "girth_dial" if dial == "diverse" else "subdiv_reuse"
    return KGS / sub / f"{base}_k3" / "full_graph.txt"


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


def measure(dial: str, base: str, rounds: int = 40) -> dict | None:
    path = dataset_path(dial, base)
    if not path.exists():
        return None
    triples = read_triples(path)
    G = skeleton(triples)
    basis = near_minimal_basis(G, rounds=rounds)
    lab = labels_on_edge(triples)
    q = q_values(basis, lab)
    lens = np.array([len(c) for c in basis], dtype=float)
    return dict(dial=dial, base=base, n_cycles=len(basis),
               median_cycle_len=float(np.median(lens)),
               median_q=float(np.median(q)), min_q=int(q.min()),
               mean_q=float(q.mean()), frac_q_le2=float((q <= 2).mean()),
               repeated_label_share=repeated_label_share(basis, lab))


