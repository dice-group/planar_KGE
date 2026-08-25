"""Near-minimal cycle basis.

`nx.cycle_basis` returns a *fundamental* basis off a spanning tree. That is a
valid basis -- the closure constraints it generates span the same cycle
space, so the choice of basis doesn't affect the theory -- but the
per-cycle statistics
(mean length, mean relation slots, sum |C|^2) are badly basis-dependent, and
the distortion is family-dependent rather than noisy: on the 32x32 lattice a
depth-first basis reports a mean cycle length of 25-33 with a longest cycle of
180-302, on a graph of girth 4 whose 961 faces are all quadrilaterals, while
on the Apollonian cell every fundamental basis is triangles and reports 3.00
under any root. Comparing families on those numbers compares traversals.

`near_minimal_basis` returns a genuine cycle basis of near-minimal total
weight: candidates are the shortest cycle through each edge (BFS with
randomised tie-breaking), sorted by length and accepted greedily while
GF(2)-independent of those already taken, repeating with fresh tie-breaks
until beta cycles are accepted. Independence is checked, not assumed -- a set
of shortest cycles need not be a basis. On 3-connected planar cells it
recovers the faces exactly (the minimum cycle basis); elsewhere it upper-bounds
the minimum, which is not computable at beta ~ 2000.

NOTE: `evaluation/evaluator.py` and `exp_runner/hard_negative.py` deliberately
still use `nx.cycle_basis`. The first keeps shipped eval_report.json fields
comparable with runs already on disk; the second SELECTS TRAINING DATA, so
changing its basis would change the graphs models were trained on. Only
reporting code should move to this function.
"""
from collections import deque

import networkx as nx

__all__ = ["near_minimal_basis"]


def _shortest_cycle_through(G, u, v, rng=None):
    """Shortest cycle through edge (u, v): BFS from u to v in G minus that
    edge. With `rng`, neighbour order is shuffled, so repeated calls return
    different shortest cycles through the same edge -- the tie-breaks that let
    a lattice recover all of its 4-faces instead of one tree-shaped subset."""
    G.remove_edge(u, v)
    prev, q = {u: None}, deque([u])
    while q:
        x = q.popleft()
        if x == v:
            break
        nbrs = list(G[x])
        if rng is not None:
            rng.shuffle(nbrs)
        for y in nbrs:
            if y not in prev:
                prev[y] = x
                q.append(y)
    G.add_edge(u, v)
    if v not in prev:
        return None
    cyc, x = [], v
    while x is not None:
        cyc.append(x)
        x = prev[x]
    return cyc                      # closing edge (u, v) implied


def near_minimal_basis(G, rounds=40, seed=0):
    """A cycle basis of near-minimal total weight, as a list of node cycles.

    Falls back to topping up with a fundamental basis if the shortest-cycle
    candidates do not span after `rounds` attempts, so the return value is
    always a complete basis (len == beta).
    """
    import random

    eidx = {frozenset(e): i for i, e in enumerate(G.edges())}
    beta = (G.number_of_edges() - G.number_of_nodes()
            + nx.number_connected_components(G))
    rng = random.Random(seed)
    pivots, basis = {}, []

    def offer(cyc):
        vec = 0
        for i in range(len(cyc)):
            vec ^= 1 << eidx[frozenset((cyc[i], cyc[(i + 1) % len(cyc)]))]
        while vec:
            p = vec.bit_length() - 1
            if p not in pivots:
                pivots[p] = vec
                basis.append(cyc)
                return
            vec ^= pivots[p]

    edges = list(G.edges())
    for rd in range(rounds):
        cands = [c for c in (_shortest_cycle_through(G, u, v, rng if rd else None)
                             for u, v in edges) if c]
        for cyc in sorted(cands, key=len):
            offer(cyc)
            if len(basis) == beta:
                return basis
    for cyc in nx.cycle_basis(G):       # guarantee completeness
        offer(cyc)
        if len(basis) == beta:
            break
    return basis
