#!/usr/bin/env python3
"""Tier-1 diagnostic (per planar_KGE_research_notes.md / THEOREM_EVALUATIONS.md):
for a trained TransE model, correlate each relation's cycle-participation
multiplicity (how many independent-cycle edges it sits on in the training
graph) against its actual trained embedding norm. Predicts a clean negative
correlation if cyclic closure is driving relation-norm shrinkage.

Also computes the Lemma-3 (delta / entity-coincidence) diagnostic: the
fraction of entities NOT forced into a coincidence class by sharing a
(head, relation) or (relation, tail) with another entity.
"""
import sys
from collections import defaultdict

import networkx as nx
import numpy as np
import torch
from scipy.stats import spearmanr


def load_triples(path):
    triples = []
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3:
                triples.append(tuple(parts))
    return triples


def cycle_participation(triples):
    """Fundamental cycle basis of the undirected training skeleton; for each
    basis cycle, count how many of its edges carry each relation type."""
    G = nx.Graph()
    edge_rels = defaultdict(set)
    for h, r, t in triples:
        if h == t:
            continue
        G.add_edge(h, t)
        edge_rels[frozenset((h, t))].add(r)

    cycles = nx.cycle_basis(G)
    participation = defaultdict(int)
    for cyc in cycles:
        n = len(cyc)
        for i in range(n):
            u, v = cyc[i], cyc[(i + 1) % n]
            for r in edge_rels[frozenset((u, v))]:
                participation[r] += 1
    beta = G.number_of_edges() - G.number_of_nodes() + nx.number_connected_components(G)
    return dict(participation), beta, len(cycles)


def cycle_participation_slotweighted(triples):
    """Slot-weighted cycle participation (TRANSE_DIAGNOSTIC_FINDINGS.md
    sec 25, Finding 3): each basis cycle contributes 1/#distinct-relations-
    on-the-cycle to every relation on its edges. The closure constraint
    sum(+-r) ~ 0 dilutes over distinct relation SLOTS, not edges -- on
    delta-safe labelings this coincides with 1/length weighting, but
    diverges (and predicts MRR where 1/length does not) once a labeling
    repeats relations around a cycle. Returns (slot_weighted, beta)."""
    import networkx as nx
    from collections import defaultdict
    G = nx.Graph()
    edge_rels = defaultdict(set)
    for h, r, t in triples:
        if h == t:
            continue
        G.add_edge(h, t)
        edge_rels[frozenset((h, t))].add(r)
    weighted = defaultdict(float)
    for cyc in nx.cycle_basis(G):
        k = len(cyc)
        edges = [(cyc[i], cyc[(i + 1) % k]) for i in range(k)]
        rels = set()
        for u, v in edges:
            rels |= edge_rels[frozenset((u, v))]
        m = max(1, len(rels))
        for u, v in edges:
            for r in edge_rels[frozenset((u, v))]:
                weighted[r] += 1.0 / m
    beta = G.number_of_edges() - G.number_of_nodes() + nx.number_connected_components(G)
    return dict(weighted), beta


def cycle_participation_weighted(triples):
    """Length-weighted cycle participation: each basis cycle of length k
    contributes 1/k to every relation on its edges (instead of 1). Motivated
    by TRANSE_DIAGNOSTIC_FINDINGS.md sec 21: a length-k constraint
    sum(+-r) ~ 0 dilutes over k relation slots, so short cycles bind harder
    -- series-parallel (long cycles) stays clean at the same beta where
    triangulations (3-cycles) break. Returns (weighted_participation, beta)."""
    G = nx.Graph()
    edge_rels = defaultdict(set)
    for h, r, t in triples:
        if h == t:
            continue
        G.add_edge(h, t)
        edge_rels[frozenset((h, t))].add(r)

    weighted = defaultdict(float)
    for cyc in nx.cycle_basis(G):
        k = len(cyc)
        for i in range(k):
            u, v = cyc[i], cyc[(i + 1) % k]
            for r in edge_rels[frozenset((u, v))]:
                weighted[r] += 1.0 / k
    beta = G.number_of_edges() - G.number_of_nodes() + nx.number_connected_components(G)
    return dict(weighted), beta


def cycle_constraint_rank(triples):
    """Rank of the cycle x relation multiplicity matrix C (each fundamental
    basis cycle is a row; entry = how many of that cycle's edges carry the
    relation). Theorem 1's rank-saturation question: once rank(C) = R_used,
    only r=0 satisfies every cycle constraint exactly -- E1 of
    FULLGRAPH_CYCLIC_CLOSURE_PLAN.md asks whether TransE damage plateaus
    there or keeps growing with constraint load. Multiplicities are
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


def coincidence_delta(triples):
    """Lemma 3: union-find over entities forced together by sharing a
    (head, relation) with another tail, or a (relation, tail) with another
    head. delta = fraction of entities in singleton (non-coincident) classes.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    by_hr = defaultdict(list)
    by_rt = defaultdict(list)
    entities = set()
    for h, r, t in triples:
        entities.add(h)
        entities.add(t)
        by_hr[(h, r)].append(t)
        by_rt[(r, t)].append(h)

    for (_, _), tails in by_hr.items():
        for x in tails[1:]:
            union(tails[0], x)
    for (_, _), heads in by_rt.items():
        for x in heads[1:]:
            union(heads[0], x)

    classes = defaultdict(int)
    for e in entities:
        classes[find(e)] += 1
    n_singleton = sum(1 for c in classes.values() if c == 1)
    delta = n_singleton / len(entities) if entities else 1.0
    return delta, len(entities), sum(1 for c in classes.values() if c > 1)


def relation_norms(run_dir):
    r2i = {}
    with open(f"{run_dir}/relation_to_idx.csv") as f:
        next(f)
        for line in f:
            idx, rel = line.rstrip("\n").split(",", 1)
            r2i[rel] = int(idx)
    ckpt = torch.load(f"{run_dir}/model.pt", map_location="cpu", weights_only=False)
    state = ckpt if isinstance(ckpt, dict) and "relation_embeddings.weight" in ckpt else ckpt.state_dict()
    W = state["relation_embeddings.weight"]
    norms = {rel: float(torch.linalg.norm(W[idx])) for rel, idx in r2i.items()}
    return norms


def main(train_path, run_dir):
    triples = load_triples(train_path)
    participation, beta, n_cycles = cycle_participation(triples)
    delta, n_ent, n_coincident_classes = coincidence_delta(triples)
    norms = relation_norms(run_dir)

    print(f"beta (cycle space dim) = {beta}, fundamental cycles used = {n_cycles}")
    print(f"delta (fraction of non-coincident entities) = {delta:.4f} "
          f"({n_ent} entities, {n_coincident_classes} multi-entity coincidence classes)\n")

    rels = sorted(norms, key=lambda r: participation.get(r, 0), reverse=True)
    print(f"{'relation':60s} {'participation':>13s} {'trained ||r||':>13s}")
    xs, ys = [], []
    for r in rels:
        p = participation.get(r, 0)
        n = norms[r]
        xs.append(p)
        ys.append(n)
        print(f"{r:60s} {p:13d} {n:13.4f}")

    rho, pval = spearmanr(xs, ys)
    print(f"\nSpearman(participation, ||r||) = {rho:.3f}  (p={pval:.4f}, n={len(xs)})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
