"""Stage 1 — planar topology families.

Each family is a class with:
  .name              short identifier
  .params            requested parameters (recorded verbatim in the manifest)
  .generate(seed)    -> networkx.Graph (undirected simple skeleton)

Trimmed to the families used by the default realization/generalization suite
(see suite.py): a beta=0 control (Tree) plus a spread of cyclic families
across the planar minor-exclusion ladder, from low to saturated per-relation
cyclic load. HubStar is the one exception -- not part of that ladder, it
isolates beta from hub/cardinality structure instead (see its docstring).
"""

import random
from collections import defaultdict

import networkx as nx


class Family:
    """Base topology family. A concrete family sets `name` and implements
    `generate(seed) -> networkx.Graph`. Randomness is confined to the given
    topology seed."""
    name = "abstract"

    def __init__(self, **params):
        self.params = params

    def generate(self, seed: int) -> nx.Graph:  # pragma: no cover
        raise NotImplementedError


class Tree(Family):
    """Random labeled tree: beta = 0, the zero-cyclic-load control."""
    name = "tree"

    def generate(self, seed):
        return nx.random_labeled_tree(self.params["n"], seed=seed)


class Outerplanar(Family):
    """Cycle plus recursively placed non-crossing chords (outer face kept)."""
    name = "outerplanar"

    def generate(self, seed):
        n, chord_frac = self.params["n"], self.params["chord_frac"]
        rng = random.Random(seed)
        G = nx.cycle_graph(n)

        def add(lo, hi, budget):
            if budget <= 0 or hi - lo < 2:
                return 0
            k = rng.randint(lo + 1, hi - 1)
            added = 0
            if not G.has_edge(lo, hi):
                G.add_edge(lo, hi)
                added = 1
            added += add(lo, k, (budget - added) // 2)
            added += add(k, hi, budget - added)
            return added

        add(0, n - 1, int(chord_frac * n))
        return G


class SeriesParallel(Family):
    """Recursive series/parallel compositions from a single edge.
    K4-minor-free (treewidth <= 2)."""
    name = "series_parallel"

    def generate(self, seed):
        target_n = self.params["target_n"]
        rng = random.Random(seed)
        G = nx.MultiGraph()
        G.add_edge(0, 1)
        nxt = 2
        while G.number_of_nodes() < target_n:
            u, v, k = rng.choice(list(G.edges(keys=True)))
            if rng.random() < 0.6:  # series: subdivide
                G.remove_edge(u, v, key=k)
                G.add_edge(u, nxt)
                G.add_edge(nxt, v)
            else:                    # parallel, kept simple via subdivision
                G.add_edge(u, nxt)
                G.add_edge(nxt, v)
            nxt += 1
        return nx.Graph(G)


class Grid(Family):
    """2-D lattice. Deterministic topology (variance is labeling-only)."""
    name = "grid"

    def generate(self, seed):
        rows, cols = self.params["rows"], self.params["cols"]
        H = nx.grid_2d_graph(rows, cols)
        mapping = {node: i for i, node in enumerate(H.nodes())}
        return nx.relabel_nodes(H, mapping)


class FlipTriangulation(Family):
    """Flip-randomized triangulation of a random point set.

    Delaunay start, then random valid geometric edge flips (diagonal swaps in
    strictly convex quadrilaterals). Flips preserve n, m, beta and planarity
    by construction; they destroy Delaunay's angle-optimal quasi-regularity,
    which spreads degree (and so per-relation load) less evenly."""
    name = "triangulated_flip"

    def generate(self, seed):
        import numpy as np
        from scipy.spatial import Delaunay

        n = self.params["n"]
        fpe = self.params.get("flips_per_edge", 10)
        rng_np = np.random.default_rng(seed)
        pts = rng_np.random((n, 2))
        tris = set(frozenset(map(int, s)) for s in Delaunay(pts).simplices)
        if fpe > 0:
            m0 = len(_tri_edges(tris))
            _flip_randomize(pts, tris, fpe * m0, random.Random(seed + 1))
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from(_tri_edges(tris))
        return G


class Apollonian(Family):
    """Planar 3-tree / stacked triangulation: iterated apex insertion into a
    random face. Maximal planar, K4-saturated, with heavy-tailed degrees —
    the suite's severest-load family."""
    name = "apollonian"

    def generate(self, seed):
        n = self.params["n"]
        rng = random.Random(seed)
        G = nx.Graph()
        G.add_edges_from([(0, 1), (1, 2), (0, 2)])
        faces = [(0, 1, 2)]
        nxt = 3
        while nxt < n:
            i = rng.randrange(len(faces))
            u, v, w = faces[i]
            G.add_edges_from([(u, nxt), (v, nxt), (w, nxt)])
            faces[i] = (u, v, nxt)
            faces.append((v, w, nxt))
            faces.append((u, w, nxt))
            nxt += 1
        return G


class PlanarBipartite(Family):
    """Stacked quadrangulation: maximal planar bipartite graph (no odd
    cycles). The bipartite counterpart of Apollonian stacking, isolating
    cycle length (4 vs 3) from degree structure."""
    name = "planar_bipartite"

    def generate(self, seed):
        n = self.params["n"]
        rng = random.Random(seed)
        G = nx.cycle_graph(4)
        faces = [(0, 1, 2, 3)]  # quad faces in cyclic order
        nxt = 4
        while nxt < n:
            i = rng.randrange(len(faces))
            u, v, w, y = faces[i]
            if rng.random() < 0.5:      # pick which diagonal pair to join
                u, v, w, y = v, w, y, u
            G.add_edges_from([(u, nxt), (w, nxt)])
            faces[i] = (u, v, w, nxt)
            faces.append((w, y, u, nxt))
            nxt += 1
        return G


class HubStar(Family):
    """Diagnostic family for isolating beta (cycle-space dimension) from
    entity-coincidence capacity (rho_card_ceiling, the hub-incident edge
    fraction cardinality patterns draw on): n_hubs primary hubs, path-
    connected, with leaves fanned out evenly (base tree, beta=0). A
    designated `secondary_hub_frac` slice of each hub's leaves absorbs all
    `extra_chords`, letting THOSE nodes cross the hub-degree threshold
    (K_MIN_HUB=4 in topology.py) while the rest of the leaves stay at degree
    1. This keeps the hub-eligible edge fraction (and so rho_card_ceiling)
    from shrinking as extra_chords/beta grows -- every other family here
    conflates the two (more cyclic load also means more hub structure);
    HubStar decouples them so a beta sweep can be attributed to beta alone.
    extra_chords=0 reduces to a pure hub-and-leaf tree (beta=0)."""
    name = "hub_star"

    def generate(self, seed):
        n = self.params["n"]
        n_hubs = self.params.get("n_hubs", 5)
        extra_chords = self.params.get("extra_chords", 0)
        secondary_hub_frac = self.params.get("secondary_hub_frac", 0.2)
        rng = random.Random(seed)

        G = nx.Graph()
        hubs = list(range(n_hubs))
        for i in range(n_hubs - 1):
            G.add_edge(hubs[i], hubs[i + 1])

        leaves = list(range(n_hubs, n))
        rng.shuffle(leaves)
        leaves_by_hub = defaultdict(list)
        for i, leaf in enumerate(leaves):
            hub = hubs[i % n_hubs]
            G.add_edge(hub, leaf)
            leaves_by_hub[hub].append(leaf)

        secondary_pool = []
        for group in leaves_by_hub.values():
            k = max(2, int(secondary_hub_frac * len(group)))
            secondary_pool.extend(group[:k])

        added, tries = 0, 0
        max_tries = 200 * max(extra_chords, 1)
        while added < extra_chords and tries < max_tries and len(secondary_pool) >= 2:
            tries += 1
            u, v = rng.sample(secondary_pool, 2)
            if G.has_edge(u, v):
                continue
            G.add_edge(u, v)
            added += 1
        return G


class RingChords(Family):
    """Hamiltonian cycle (beta=1) plus beta-1 random non-adjacent chords. Each
    added chord raises the first Betti number by exactly 1, so realized
    beta = params['beta'] at fixed n -- an exact beta dial independent of R
    (used by the r_axis/dose_splits dials to scale beta and R separately)."""
    name = "ring_chords"

    def generate(self, seed):
        n, beta = self.params["n"], self.params["beta"]
        rng = random.Random(seed)
        G = nx.cycle_graph(n)                 # n nodes, n edges -> beta = 1
        need = max(beta - 1, 0)
        nodes = list(range(n))
        added, tries = 0, 0
        max_tries = 200 * max(need, 1) + 1000
        while added < need and tries < max_tries:
            tries += 1
            u, v = rng.sample(nodes, 2)
            if G.has_edge(u, v):
                continue
            G.add_edge(u, v)
            added += 1
        self.params["realized_beta"] = added + 1
        return G


class GridChords(Family):
    """Cycle-parity dial at matched beta: the 2-D grid (bipartite, all faces
    4-cycles) plus `n_chords` extra chords of one `kind`, exploiting the
    grid's 2-coloring by (i+j) mod 2 -- a chord between same-color vertices
    creates ONLY odd cycles through it, between opposite colors only even:

      odd3   (i,j)-(i+1,j+1)  same color,     shortest new cycle 3 (odd)
      even4  (i,j)-(i+1,j+2)  opposite color, shortest new cycle 4 (even)
      odd5   (i,j)-(i+2,j+2)  same color,     shortest new cycle 5 (odd)

    Arms with the same n_chords have byte-identical bases and identical
    beta (= grid beta + n_chords) and R; chord locality is comparable. The
    odd3/even4/odd5 bracket separates parity from cycle length: a pure
    length effect orders arms 3 < 4 < 5 monotonically, a pure parity effect
    moves both odd arms off even4 together. Note the parity/length
    confound is irreducible (odd cycles can't have length 4), hence the
    bracket; and even4/odd5 chords are geometrically non-planar on the
    lattice while odd3's are planar -- the arms are compared on cycle
    structure, not the planarity bit."""
    name = "grid_chords"

    _OFFSETS = {"odd3": (1, 1), "even4": (1, 2), "odd5": (2, 2)}

    def generate(self, seed):
        rows, cols = self.params["rows"], self.params["cols"]
        n_chords = self.params["n_chords"]
        di, dj = self._OFFSETS[self.params["kind"]]
        rng = random.Random(seed)
        H = nx.grid_2d_graph(rows, cols)
        candidates = [((i, j), (i + di, j + dj))
                      for i in range(rows - di) for j in range(cols - dj)]
        rng.shuffle(candidates)
        added = 0
        for u, v in candidates:
            if added >= n_chords:
                break
            if not H.has_edge(u, v):
                H.add_edge(u, v)
                added += 1
        if added < n_chords:
            raise ValueError(f"only {added}/{n_chords} {self.params['kind']} "
                             f"chords fit on a {rows}x{cols} grid")
        mapping = {(i, j): i * cols + j for i in range(rows) for j in range(cols)}
        return nx.relabel_nodes(H, mapping)


class Subdivided(Family):
    """Girth dial at fixed beta: wraps a base family and replaces every edge
    of the realized base skeleton with a path of `sub_k`+1 edges (`sub_k`
    fresh degree-2 vertices per edge). Subdivision is a homeomorphism, so
    beta, planarity and the minor-exclusion rung are preserved exactly,
    while every cycle's length is multiplied by `sub_k`+1 -- and, under
    delta-safe diverse labeling, so is its distinct-relation slot count
    |l(C)|. With the Signature held fixed across `sub_k` this moves T1c's
    denominator (slot dilution) while beta, R and beta/R all stay put --
    the within-family version of the girth ordering the minor-exclusion
    ladder can only show confounded with family. sub_k=0 is the base family
    verbatim.

    Node/edge counts necessarily grow with sub_k (n + k*m0, (k+1)*m0); pair
    each cyclic base with a subdivided tree control of the same sub_k so
    size-driven MRR drift is measurable on a beta=0 skeleton."""
    name = "subdivided"

    def __init__(self, base: str, sub_k: int = 1, **base_params):
        super().__init__(base=base, sub_k=sub_k, **base_params)

    def generate(self, seed):
        base_params = {k: v for k, v in self.params.items()
                       if k not in ("base", "sub_k")}
        G = FAMILIES[self.params["base"]](**base_params).generate(seed)
        k = self.params["sub_k"]
        if k == 0:
            return G
        H = nx.Graph()
        H.add_nodes_from(G.nodes())
        nxt = max(G.nodes()) + 1
        for u, v in G.edges():
            prev = u
            for _ in range(k):
                H.add_edge(prev, nxt)
                prev = nxt
                nxt += 1
            H.add_edge(prev, v)
        return H


class SkewPlanar(Family):
    """Near-planar EXIT dial: wraps a planar base family and adds `k` random
    long-range chords, leaving planarity by a controlled amount. skewness <= k
    and Euler slack m <= 3n - 6 + k; random long chords rarely close triangles,
    so the triangle/motif budget is nearly invariant while the planarity bit
    flips -- a surgical instrument-validity test (does merely leaving planarity,
    without adding local cyclic structure, move MRR?). Each added chord raises
    beta by 1, so pair a cyclic reading with the k=0 base (planar, same seed).
    force_nonplanar=True accepts only planarity-violating chords, making k the
    realized skewness bound exactly. k=0 is the base family verbatim.

    Complements GridChords (which stays inside the suite and dials cycle
    PARITY on the lattice); this one is the only family that crosses the
    Kuratowski boundary K5/K3,3 outward."""
    name = "skew_planar"

    def __init__(self, base: str, k: int = 1, force_nonplanar: bool = False,
                 **base_params):
        super().__init__(base=base, k=k, force_nonplanar=force_nonplanar,
                         **base_params)

    def generate(self, seed):
        base_params = {kk: v for kk, v in self.params.items()
                       if kk not in ("base", "k", "force_nonplanar")}
        G = FAMILIES[self.params["base"]](**base_params).generate(seed)
        k = self.params["k"]
        if k == 0:
            return G
        force = self.params["force_nonplanar"]
        rng = random.Random(seed + 7)
        H = G.copy()
        nodes = list(H.nodes())
        added, tries = 0, 0
        while added < k and tries < 500 * max(k, 1):
            tries += 1
            u, v = rng.sample(nodes, 2)
            if H.has_edge(u, v):
                continue
            H.add_edge(u, v)
            if force and nx.check_planarity(H)[0]:
                H.remove_edge(u, v)
                continue
            added += 1
        self.params["realized_k"] = added
        return H


class K5Planted(Family):
    """Planted-Kuratowski EXIT dial: wraps a base family and completes all
    10 edges among each of `q` disjoint random 5-vertex samples
    -- q explicit K5 subgraphs, the sharpest planarity violation the suite can
    exhibit. Unlike SkewPlanar's diffuse long chords, each plant injects dense
    local cyclic structure (10 edges, several triangles) at once, so it moves
    both the planarity bit and the motif budget together. q=0 is the base
    family verbatim."""
    name = "k5_planted"

    def __init__(self, base: str, q: int = 1, **base_params):
        super().__init__(base=base, q=q, **base_params)

    def generate(self, seed):
        base_params = {kk: v for kk, v in self.params.items()
                       if kk not in ("base", "q")}
        G = FAMILIES[self.params["base"]](**base_params).generate(seed)
        q = self.params["q"]
        if q == 0:
            return G
        rng = random.Random(seed + 11)
        H = G.copy()
        nodes = list(H.nodes())
        planted = []
        for _ in range(q):
            vs = rng.sample(nodes, 5)
            for i in range(5):
                for j in range(i + 1, 5):
                    H.add_edge(vs[i], vs[j])
            planted.append(sorted(vs))
        self.params["planted"] = planted
        return H


# ---------------------------------------------------------------- flip chain

def _tri_edges(tris):
    seen = set()
    for t in tris:
        a, b, c = tuple(t)
        for e in (frozenset((a, b)), frozenset((b, c)), frozenset((a, c))):
            if e not in seen:
                seen.add(e)
    return [tuple(e) for e in seen]


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _proper_intersect(p1, p2, p3, p4):
    d1 = _orient(p3, p4, p1)
    d2 = _orient(p3, p4, p2)
    d3 = _orient(p1, p2, p3)
    d4 = _orient(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def _flip_randomize(pts, tris, n_attempts, rng):
    opp = defaultdict(set)
    for t in tris:
        a, b, c = tuple(t)
        opp[frozenset((a, b))].add(c)
        opp[frozenset((b, c))].add(a)
        opp[frozenset((a, c))].add(b)
    edge_list = list(opp.keys())
    edge_set = set(edge_list)
    flips = 0
    for _ in range(n_attempts):
        e = edge_list[rng.randrange(len(edge_list))]
        if e not in edge_set:
            continue
        o = opp.get(e)
        if not o or len(o) != 2:
            continue
        u, v = tuple(e)
        w, x = tuple(o)
        new_e = frozenset((w, x))
        if new_e in edge_set:
            continue
        if not _proper_intersect(pts[u], pts[v], pts[w], pts[x]):
            continue
        tris.discard(frozenset((u, v, w)))
        tris.discard(frozenset((u, v, x)))
        tris.add(frozenset((u, w, x)))
        tris.add(frozenset((v, w, x)))
        del opp[e]
        edge_set.discard(e)
        opp[new_e] = {u, v}
        edge_set.add(new_e)
        edge_list.append(new_e)
        for edge, old, new in ((frozenset((u, w)), v, x),
                               (frozenset((v, w)), u, x),
                               (frozenset((u, x)), v, w),
                               (frozenset((v, x)), u, w)):
            s = opp[edge]
            s.discard(old)
            s.add(new)
        flips += 1
    return flips


FAMILIES = {cls.name: cls for cls in
            (Tree, Outerplanar, SeriesParallel, Grid, FlipTriangulation,
             Apollonian, PlanarBipartite, HubStar, Subdivided, GridChords,
             SkewPlanar, K5Planted, RingChords)}
