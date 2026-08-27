#!/usr/bin/env python3
"""cycle_constraint_rank: the rank of the cycle x relation multiplicity
matrix, used by `dials.RAxisDial` to report kappa (the constraint rank)
alongside beta and R on the r-axis grid (`main.py dial r_axis`, used by
04_holdout_generalization.sh / 11_nonplanar_discussion.sh).
"""
from collections import defaultdict

import networkx as nx
import numpy as np


def cycle_constraint_rank(triples):
    """Rank of the cycle x relation multiplicity matrix C (each fundamental
    basis cycle is a row; entry = how many of that cycle's edges carry the
    relation). The rank-saturation question: once rank(C) = R_used,
    only r=0 satisfies every cycle constraint exactly -- does TransE damage
    plateau there or keep growing with constraint load? Multiplicities are
    unsigned (edge orientation within the cycle is ignored), so this is an
    upper-bound proxy for the signed constraint rank -- fine for detecting
    the saturation point, noted in the output."""
    G = nx.Graph()
    edge_rels = defaultdict(set)
    for h, r, t in triples:
        if h == t:
            continue
        G.add_edge(h, t)
        edge_rels[frozenset((h, t))].add(r)

    rels = sorted({r for _, r, _ in triples})
    r_idx = {r: i for i, r in enumerate(rels)}
    rows = []
    for cyc in nx.cycle_basis(G):
        row = np.zeros(len(rels))
        n = len(cyc)
        for i in range(n):
            u, v = cyc[i], cyc[(i + 1) % n]
            for r in edge_rels[frozenset((u, v))]:
                row[r_idx[r]] += 1
        rows.append(row)
    if not rows:
        return 0, len(rels)
    return int(np.linalg.matrix_rank(np.array(rows))), len(rels)
