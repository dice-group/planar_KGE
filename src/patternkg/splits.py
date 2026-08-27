"""Connectivity-preserving train/test splits (train/test only, no valid).

pattern_aware_split (the default — pipeline.py uses this) guarantees TRAIN
STAYS CONNECTED (the undirected entity graph induced by train keeps every
connected component of the full graph intact — no entity isolated, no
component divided): a stratified split draws ~test_frac of every relation's
triples (generic and diverse, histogram mirrors the full graph's — the
headline Test MRR is read alongside the evaluator's per-role breakdown post
hoc), with one added guarantee — a symmetric/inverse pattern instance never
has both directions held out, so the pattern-role slice of test is 100%
entailed by an in-train partner.

On low-beta topologies (the tree control: beta=0) nearly every edge is a
bridge, so the spanning-forest pin leaves only pattern-implied directions
holdable and the test set is small — exp_runner skips a generalization run
below MIN_TEST_TRIPLES.
"""

import random
from collections import defaultdict

from . import naming




def _spanning_forest_pairs(all_triples):
    """Undirected entity pairs of a spanning forest of the entity graph."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:            # path compression
            parent[x], x = root, parent[x]
        return root

    forest = set()
    for (h, _, t) in all_triples:
        if h == t:                          # self-loop can't aid connectivity
            continue
        rh, rt = find(h), find(t)
        if rh != rt:
            parent[rh] = rt
            forest.add(frozenset((h, t)))
    return forest


def _pattern_partner(tr):
    """The triple that entails ``tr`` under its relation's declared pattern
    (None for roles with no entailment rule). symmetric: (h,rS,t) <->
    (t,rS,h); inverse: (h,rI,t) <-> (t,rI_inv,h). Pure naming — the prefix
    scheme is self-describing, no registry needed."""
    h, r, t = tr
    role = naming.role_of(r)
    if role == "symmetric":
        return (t, r, h)
    if role == "inverse":
        base = r[:-len("_inv")] if r.endswith("_inv") else r + "_inv"
        return (t, base, h)
    return None


def pattern_aware_split(all_triples, test_frac=0.1,
                        min_train_per_rel=1, seed=0):
    """Connectivity-preserving, pattern-aware train/test split —
    pipeline.py's default. Returns ``{"train", "test", "stats"}``.

    The test set is GENERIC AND DIVERSE: ~``test_frac`` of every relation's
    triples (stratified, so the test relation histogram mirrors the full
    graph's — background, cardinality, symmetric and inverse roles all
    present in proportion), while train keeps every connected component of
    the full graph intact (no entity isolated, no component divided). A
    symmetric/inverse pattern instance NEVER has both of its directions held
    out: whenever a pattern triple lands in test, its partner (the reverse
    direction on the same edge) is guaranteed to be in train, so the
    pattern-role slice of the test set is 100% entailed — post-hoc analysis
    can cleanly separate inference (the symmetric/inverse ``by_role``
    slice — every such triple is derivable from train by its pattern's
    rule) from interpolation (the background/cardinality slice — nothing in
    train determines those; near-random MRR there is expected).

    Post-hoc axes this feeds: ``eval_report.json``'s per-role MRR breakdown
    (evaluation/evaluator.py) and the per-triple detour lengths pipeline.py
    writes to ``detour_lengths.json`` (``test_detour_lengths`` below) for
    difficulty binning.

    ``stats`` adds ``n_test_entailed`` (pattern-role test triples — all of
    them entailed by construction) on top of ``_split_stats``'s fields.
    """
    rng = random.Random(seed)
    seen, triples = set(), []
    for tr in all_triples:
        tr = tuple(tr)
        if tr not in seen:
            seen.add(tr)
            triples.append(tr)

    forest = _spanning_forest_pairs(triples)

    pinned = set()
    used_pair = set()
    by_rel = defaultdict(list)
    for tr in triples:
        h, r, t = tr
        pair = frozenset((h, t))
        if pair in forest and pair not in used_pair:
            used_pair.add(pair)
            pinned.add(tr)
        else:
            by_rel[r].append(tr)

    test = set()
    for r in sorted(by_rel):
        cands = by_rel[r]
        rng.shuffle(cands)
        n_total_r = sum(1 for x in triples if x[1] == r)
        n_test = int(round(test_frac * n_total_r))
        keep_floor = max(0, min_train_per_rel - (n_total_r - len(cands)))
        n_test = max(0, min(n_test, len(cands) - keep_floor))
        picked = 0
        for tr in cands:
            if picked >= n_test:
                break
            # the pattern-aware guard: never hold out both directions of a
            # symmetric/inverse instance -- the partner staying in train is
            # what makes the pattern-role test slice entailed.
            partner = _pattern_partner(tr)
            if partner is not None and partner in test:
                continue
            test.add(tr)
            picked += 1

    train = [tr for tr in triples if tr not in test]
    test = [tr for tr in triples if tr in test]

    stats = _split_stats(triples, train, test, forest)
    stats.update({
        "protocol": "pattern_aware",
        "n_test_entailed": sum(1 for (_, r, _) in test
                               if naming.role_of(r) in ("symmetric", "inverse")),
    })
    return {"train": train, "test": test, "stats": stats}


def _split_stats(triples, train, test, forest):
    rels = defaultdict(lambda: [0, 0])
    for (_, r, _) in train:
        rels[r][0] += 1
    for (_, r, _) in test:
        rels[r][1] += 1
    ents_train = {e for (h, _, t) in train for e in (h, t)}
    ents_test = {e for (h, _, t) in test for e in (h, t)}
    rels_train = {r for (_, r, _) in train}
    rels_test = {r for (_, r, _) in test}
    by_role = defaultdict(int)
    for (_, r, _) in test:
        by_role[naming.role_of(r)] += 1
    return {
        "n_full": len(triples), "n_train": len(train), "n_test": len(test),
        "test_frac_realized": len(test) / len(triples) if triples else 0.0,
        "spanning_forest_edges": len(forest),
        "entities_train": len(ents_train), "entities_test": len(ents_test),
        "test_entities_unseen_in_train": len(ents_test - ents_train),
        "test_relations_unseen_in_train": len(rels_test - rels_train),
        "relations_total": len(rels_train | rels_test),
        # only "inverse"-role test triples are logically entailed by an
        # in-train partner (the reverse direction); background/cardinality
        # test triples are arbitrary interpolation, not inference.
        "test_by_role": dict(sorted(by_role.items())),
    }


def test_detour_lengths(train: list[tuple], test: list[tuple]) -> dict:
    """For each test triple (h, r, t), the shortest path length between h
    and t in TRAIN's entity graph (undirected, deduplicated pairs). Always
    finite: train preserves the full graph's connectivity, so h and t are
    guaranteed to be in the same component. A length of 1 means some OTHER
    train relation directly connects the same pair -- for an inverse-pattern
    test triple this is the expected, trivial case (the reverse direction
    entails it); for a background/cardinality test triple a short detour
    means the held-out prediction has a cheap structural shortcut in train,
    independent of whether the model has learned anything about the held-out
    relation itself. Longer detours are the closer-to-honest generalization
    tests. Keyed by the triple tuple; returns {} if test is empty."""
    import networkx as nx
    G = nx.Graph()
    G.add_edges_from({frozenset((h, t)) for (h, _, t) in train if h != t})
    lengths = {}
    for (h, r, t) in test:
        if h == t:
            lengths[(h, r, t)] = 0
            continue
        try:
            lengths[(h, r, t)] = nx.shortest_path_length(G, h, t)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            lengths[(h, r, t)] = None   # should not happen; connectivity is preserved
    return lengths


def summarize_detour(lengths: dict) -> dict:
    """Histogram + summary of test_detour_lengths' output, bucketed as
    {1: trivial one-hop shortcut, "2-2", "3-3", "4-5", "6+": genuine
    detours, "none": no path found (a connectivity-invariant violation,
    should be empty)}."""
    vals = list(lengths.values())
    if not vals:
        return {"n": 0}
    bins = {"1": 0, "2-2": 0, "3-3": 0, "4-5": 0, "6+": 0, "none": 0}
    for d in vals:
        if d is None:
            bins["none"] += 1
        elif d <= 1:
            bins["1"] += 1
        elif d == 2:
            bins["2-2"] += 1
        elif d == 3:
            bins["3-3"] += 1
        elif d <= 5:
            bins["4-5"] += 1
        else:
            bins["6+"] += 1
    finite = [d for d in vals if d is not None]
    return {"n": len(vals), "bins": bins,
           "mean": sum(finite) / len(finite) if finite else float("nan"),
           "min": min(finite) if finite else None,
           "max": max(finite) if finite else None}


def verify_connected_split(train, test, all_triples):
    """Return a list of invariant violations ([] == sound)."""
    import networkx as nx
    problems = []
    full = set(tuple(t) for t in all_triples)
    tr = [tuple(t) for t in train]
    te = [tuple(t) for t in test]
    tr_s, te_s = set(tr), set(te)
    if len(tr) != len(tr_s):
        problems.append(f"train: {len(tr) - len(tr_s)} duplicate rows")
    if len(te) != len(te_s):
        problems.append(f"test: {len(te) - len(te_s)} duplicate rows")
    if tr_s & te_s:
        problems.append(f"train∩test: {len(tr_s & te_s)} shared triples")
    if (tr_s | te_s) != full:
        miss, extra = full - (tr_s | te_s), (tr_s | te_s) - full
        problems.append(f"partition != full (missing {len(miss)}, extra {len(extra)})")

    ents_tr = {e for (h, _, t) in tr for e in (h, t)}
    rels_tr = {r for (_, r, _) in tr}
    unseen_e = {e for (h, _, t) in te for e in (h, t)} - ents_tr
    unseen_r = {r for (_, r, _) in te} - rels_tr
    if unseen_e:
        problems.append(f"test has {len(unseen_e)} entities absent from train")
    if unseen_r:
        problems.append(f"test has {len(unseen_r)} relations absent from train")

    Gf = nx.Graph((h, t) for (h, _, t) in full if h != t)
    Gt = nx.Graph((h, t) for (h, _, t) in tr if h != t)
    Gt.add_nodes_from(Gf.nodes())
    if nx.number_connected_components(Gt) != nx.number_connected_components(Gf):
        problems.append(
            f"train connectivity broken: {nx.number_connected_components(Gt)} "
            f"components vs {nx.number_connected_components(Gf)} in full graph")
    return problems


def _edge_cycle_participation(triples):
    """Per-undirected-edge fundamental-cycle-basis participation count: how
    many cycles of an (arbitrary) nx.cycle_basis the edge sits on -- the
    per-instance analogue of the beta/|R| reuse index, at edge instead of
    relation granularity."""
    import networkx as nx
    G = nx.Graph()
    for h, r, t in triples:
        if h != t:
            G.add_edge(h, t)
    raw = defaultdict(int)
    for cyc in nx.cycle_basis(G):
        k = len(cyc)
        for i in range(k):
            e = frozenset((cyc[i], cyc[(i + 1) % k]))
            raw[e] += 1
    return dict(raw)


def dose_matched_split(point_triples, quotas=None, min_train_per_rel=1,
                       seed=0):
    """ONE held-out edge set, applied identically at every point of a
    vocabulary sweep -- the generalization-side counterpart of the
    reuse-index dial.

    A within-graph split makes the load covariate a contrast between buckets
    of the same graph, which confounds it with whatever role mix that
    contrast carries. The vocabulary sweep moves load BETWEEN graphs instead
    (skeleton, seed and edge set fixed; only the background vocabulary
    grows, so beta and |E| are constant and beta/|R| moves through the
    denominator). Reading held-out scores along that axis needs a test set
    that does not itself move, which is what this function builds.

    ``point_triples`` maps a point name to that point's triple list. Every
    point must be a relabeling of ONE skeleton: same undirected pairs, same
    number of triples per pair, same pattern placement. The labeler puts the
    symmetric/inverse/cardinality passes before the background fill, so a
    sweep over ``Signature.n_background`` satisfies this exactly -- verified
    on load_sweep_outer, where the pattern pairs are identical at
    n_background 3 and 800 -- and this function REQUIRES it rather than
    assuming it: a mismatch raises.

    Held-out classes (fixed per pair, so the test set is role-matched along
    the whole axis by construction):

      entailed     -- one direction of a symmetric/inverse instance, the
                      partner pinned into train. The only class that is
                      recoverable by a rule, hence the only one whose raw
                      Hits@1 carries signal -- background and cardinality
                      holdouts are interpolation, near-random by design;
                      they are here as the unentailed floor, and for the
                      geometric layer, which is defined on them too.
      background   -- a unique-pair non-forest background edge.
      cardinality  -- a unique-pair non-forest cardinality edge.

    Eligibility is intersected over ALL points: a pair is holdable only if
    at every point its relation there keeps more than ``min_train_per_rel``
    triples in train. That floor binds hardest at the large-|R| end, where a
    background relation carries one or two triples in total, so the realized
    quota is set by the sweep's last point -- deliberately, since the
    alternative is a test set that thins out exactly where the dose is
    largest (the failure mode of reading pattern_aware_split along this
    axis: on load_sweep_outer its test set falls from 154 triples with 120
    background at n_background=3 to 34 triples with ZERO background at 250
    and above).

    Returns ``{"points": {name: {"train", "test"}}, "test_pairs",
    "test_classes", "participation", "stats"}`` -- ``test`` is in the same
    order at every point, so index i is the same skeleton edge everywhere,
    and ``participation`` gives each held-out pair's fundamental-cycle-basis
    count on the shared skeleton (a per-instance load covariate, constant
    along the axis, for the rank-correlation reading).
    """
    quotas = dict(quotas or {"entailed": 60, "background": 150,
                             "cardinality": 60})
    rng = random.Random(seed)

    points = {}
    for name, rows in point_triples.items():
        seen, tri = set(), []
        for tr in rows:
            tr = tuple(tr)
            if tr not in seen:
                seen.add(tr)
                tri.append(tr)
        points[name] = tri
    names = list(points)
    if not names:
        raise ValueError("dose_matched_split: no points given")

    def pair_map(tri):
        out = defaultdict(list)
        for h, r, t in tri:
            if h != t:
                out[frozenset((h, t))].append((h, r, t))
        return out

    pmaps = {n: pair_map(points[n]) for n in names}
    ref = names[0]
    ref_pairs = set(pmaps[ref])
    for n in names[1:]:
        if set(pmaps[n]) != ref_pairs:
            raise ValueError(f"dose_matched_split: point {n!r} has a different "
                             "undirected edge set than {ref!r} -- the points "
                             "must be relabelings of one skeleton")
        for p in ref_pairs:
            if len(pmaps[n][p]) != len(pmaps[ref][p]):
                raise ValueError(f"dose_matched_split: point {n!r} differs from "
                                 f"{ref!r} in triple count on pair {sorted(p)}")

    # class per pair, decided once on the reference point and required to
    # agree everywhere (pattern relation names do not depend on
    # n_background, so pattern pairs are literally identical across points)
    def classify(p):
        trips = pmaps[ref][p]
        if len(trips) == 2:
            roles = {naming.role_of(r) for _, r, _ in trips}
            if roles & {"symmetric", "inverse"}:
                return "entailed"
            return None                       # parallel non-pattern pair
        if len(trips) != 1:
            return None
        role = naming.role_of(trips[0][1])
        if role == "background":
            return "background"
        if role == "cardinality":
            return "cardinality"
        return None

    pair_class = {p: classify(p) for p in ref_pairs}

    # Forest from a canonical pair ORDER, not from a triple order: the
    # skeleton is shared, so the pinned set must be too. Connectivity caps
    # the holdable edges at |E| - |V| + 1 = beta exactly, and an
    # unprioritised greedy forest spends that budget in proportion to the
    # vocabulary mix -- which on a low-beta arm leaves a handful of entailed
    # candidates and no way to reach quota. So one quota's worth of pairs per
    # class is RESERVED (shuffled, seeded) and offered to the forest LAST:
    # the tree is built from everything else first, and the reserved pairs
    # stay outside it unless connectivity actually needs them. Every point
    # and every arm applies the same rule and nothing is ever pooled across
    # classes, so the resulting class enrichment is a design constant, not a
    # per-cell accident.
    by_class = defaultdict(list)
    for p in sorted(ref_pairs, key=lambda p: tuple(sorted(p))):
        if pair_class[p] is not None:
            by_class[pair_class[p]].append(p)
    reserved = set()
    for cls, pool in sorted(by_class.items()):
        pool = list(pool)
        rng.shuffle(pool)
        reserved.update(pool[:quotas.get(cls, 0)])
    canon = [(min(p), "_", max(p))
             for p in sorted(ref_pairs,
                             key=lambda p: (p in reserved, tuple(sorted(p))))]
    forest = _spanning_forest_pairs(canon)
    participation = _edge_cycle_participation(canon)

    cands = []
    for p in sorted(ref_pairs, key=lambda p: tuple(sorted(p))):
        if p in forest:
            continue
        cls = pair_class[p]
        if cls is None:
            continue
        if cls == "entailed":
            held = {n: min(pmaps[n][p]) for n in names}
            partner = {n: max(pmaps[n][p]) for n in names}
            if any(_pattern_partner(held[n]) != partner[n] for n in names):
                continue                      # not an entailing pair after all
        else:
            held = {n: pmaps[n][p][0] for n in names}
        cands.append((p, cls, held))
    rng.shuffle(cands)

    rel_left = {n: defaultdict(int) for n in names}
    for n in names:
        for _, r, _ in points[n]:
            rel_left[n][r] += 1

    test_pairs, test_classes, held_by_point = [], [], {n: [] for n in names}
    need = dict(quotas)
    blocked_by_floor = 0
    for p, cls, held in cands:
        if need.get(cls, 0) <= 0:
            continue
        if any(rel_left[n][held[n][1]] <= min_train_per_rel for n in names):
            blocked_by_floor += 1
            continue
        for n in names:
            rel_left[n][held[n][1]] -= 1
            held_by_point[n].append(held[n])
        test_pairs.append(tuple(sorted(p)))
        test_classes.append(cls)
        need[cls] -= 1

    out_points = {}
    for n in names:
        test_set = set(held_by_point[n])
        out_points[n] = {"train": [tr for tr in points[n] if tr not in test_set],
                         "test": list(held_by_point[n])}

    realized = defaultdict(int)
    for c in test_classes:
        realized[c] += 1
    stats = _split_stats(points[ref], out_points[ref]["train"],
                         out_points[ref]["test"], forest)
    stats.update({
        "protocol": "dose_matched",
        "points": names,
        "dose": {"requested": quotas, "realized": dict(realized),
                 "n_candidate_pairs": len(cands),
                 "n_blocked_by_rel_floor": blocked_by_floor,
                 "n_reserved_pinned_by_connectivity":
                     len(reserved & forest),
                 "min_train_per_rel": min_train_per_rel},
    })
    return {"points": out_points, "test_pairs": test_pairs,
            "test_classes": test_classes,
            "participation": [participation.get(frozenset(p), 0)
                              for p in test_pairs],
            "stats": stats}
