"""Connectivity-preserving train/test splits (train/test only, no valid).

Two split protocols, both guaranteeing TRAIN STAYS CONNECTED (the
undirected entity graph induced by train keeps every connected component of
the full graph intact — no entity isolated, no component divided):

  pattern_aware_split (the default — pipeline.py uses this) — a
    stratified split plus one pattern-aware guarantee: test still draws
    ~test_frac of EVERY relation's triples (generic and diverse, histogram
    mirrors the full graph's — the headline Test MRR is read alongside the
    evaluator's per-role breakdown post hoc), but a symmetric/inverse
    pattern instance never has both directions held out, so the
    pattern-role slice of test is 100% entailed by an in-train partner and
    the post-hoc inference-vs-interpolation reading is exact rather than
    lucky.

  connected_relational_split (kept for comparison) — the same stratified
    draw WITHOUT the pattern guard: a non-forest pattern edge can lose both
    directions to test, quietly polluting the "entailed" slice. Also
    shared by both: on low-beta topologies (the tree control: beta=0)
    nearly every edge is a bridge, so the spanning-forest pin leaves only
    pattern-implied directions holdable and the test set is small —
    exp_runner skips a generalization run below MIN_TEST_TRIPLES.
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


def connected_relational_split(all_triples, test_frac=0.1,
                               min_train_per_rel=1, seed=0):
    """Split ``all_triples`` into connected-train / stratified-test (no valid).

    Superseded by ``pattern_aware_split`` as pipeline.py's default — see the
    module docstring for why. Returns ``{"train", "test", "stats"}``.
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
    for r, cands in by_rel.items():
        rng.shuffle(cands)
        n_total_r = sum(1 for x in triples if x[1] == r)
        n_test = int(round(test_frac * n_total_r))
        n_test = min(n_test, max(0, len(cands) - 0))
        keep_floor = max(0, min_train_per_rel - (n_total_r - len(cands)))
        n_test = max(0, min(n_test, len(cands) - keep_floor))
        test.update(cands[:n_test])

    train = [tr for tr in triples if tr not in test]
    test = [tr for tr in triples if tr in test]

    stats = _split_stats(triples, train, test, forest)
    return {"train": train, "test": test, "stats": stats}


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
    """``connected_relational_split`` plus one pattern-aware guarantee —
    pipeline.py's default. Same return shape: ``{"train", "test", "stats"}``.

    The test set is GENERIC AND DIVERSE: ~``test_frac`` of every relation's
    triples (stratified, so the test relation histogram mirrors the full
    graph's — background, cardinality, symmetric and inverse roles all
    present in proportion), with the spanning-forest/connectivity behavior
    of the legacy split. The single change from the legacy split: a
    symmetric/inverse pattern instance NEVER has both of its directions held
    out. Whenever a pattern triple lands in test, its partner (the reverse
    direction on the same edge) is guaranteed to be in train, so the
    pattern-role slice of the test set is 100% entailed — post-hoc analysis
    can cleanly separate inference (the symmetric/inverse ``by_role``
    slice — every such triple is derivable from train by its pattern's
    rule) from interpolation (the background/cardinality slice — nothing in
    train determines those; near-random MRR there is expected). Under the
    legacy split this held only by luck: a
    non-forest pattern edge could lose both directions to test, leaving the
    "entailed" slice partially unentailed and the post-hoc reading dirty.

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


def premise_ablated_split(all_triples, test_frac=0.1, min_train_per_rel=1,
                          seed=0, ablate_roles=("inverse",)):
    """Paired premise-ablation control for pattern_aware_split (item D of
    the mediation-chain plan). Identical topology/labeling/split as the
    plain pattern_aware_split with the SAME seed -- test.txt is exactly the
    same triples -- except that for every held-out `ablate_roles` test
    triple, its entailing PARTNER (the reverse direction on the same edge,
    via _pattern_partner) is ALSO removed from train (deleted outright, not
    moved to any split file).

    Delta = MRR(paired plain-split inverse slice) - MRR(this split's
    inverse slice) is the rule-USE signal with interpolation subtracted
    out: if a model's entailed MRR barely drops once its premise is gone,
    it wasn't using the premise/rule to answer it in the first place.

    Returns the same {"train", "test", "stats"} shape, with
    stats["n_ablated_premises"] added.
    """
    parts = pattern_aware_split(all_triples, test_frac=test_frac,
                                min_train_per_rel=min_train_per_rel, seed=seed)
    test_set = set(parts["test"])
    ablated = set()
    for tr in parts["test"]:
        _, r, _ = tr
        if naming.role_of(r) in ablate_roles:
            partner = _pattern_partner(tr)
            if partner is not None and partner not in test_set:
                ablated.add(partner)

    train = [tr for tr in parts["train"] if tr not in ablated]
    stats = dict(parts["stats"])
    stats["n_ablated_premises"] = len(ablated)
    return {"train": train, "test": parts["test"], "stats": stats}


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


def _pair_detour(adj, h, t, banned_pair, cutoff=4):
    """Shortest h-t path length in the undirected skeleton `adj`, ignoring
    the direct h-t edge (`banned_pair`), BFS with depth cutoff. Returns
    2..cutoff-1 exactly, or `cutoff` meaning ">= cutoff (or none)"."""
    if h == t:
        return cutoff
    frontier, seen, depth = {h}, {h}, 0
    while frontier and depth < cutoff:
        depth += 1
        nxt = set()
        for u in frontier:
            for v in adj.get(u, ()):
                if depth == 1 and frozenset((u, v)) == banned_pair:
                    continue
                if v == t:
                    return depth if depth >= 2 else 2
                if v not in seen:
                    seen.add(v)
                    nxt.add(v)
        frontier = nxt
    return cutoff


def evidence_aware_split(all_triples, quotas=None, min_train_per_rel=1,
                         seed=0):
    """R12's S3+S5 split: the test set is drawn to fill per-EVIDENCE-CLASS
    quotas, with each class GUARANTEED against the final train set by
    pinning the evidence into train at selection time — evidence, not
    relation frequency, is the designed variable. Same return shape as the
    other splits plus ``stats["evidence"]`` and a parallel
    ``test_classes`` list.

    Classes:

      pair   — one direction of a symmetric/inverse instance; the partner
               is pinned into train (the old inverse guard, extended to
               symmetric = S5). Entailed by a rule.
      path2  — an edge (unique on its entity pair, both directions) whose
               endpoints have a common neighbor m; every triple on the
               (h,m) and (m,t) pairs is pinned into train. Compositional
               evidence of length 2, guaranteed to survive later removals.
      path3  — same, full-graph detour exactly 3; the 3-hop path's pairs
               pinned. (Post-hoc classifiers that only test common
               neighbors will read this as 'far'; the designed label is
               recorded in the manifest.)
      far    — unique-pair edge whose FULL-GRAPH detour is >= 4: removing
               edges only lengthens detours, so the class holds against
               any final train set with no pinning needed.

    quotas: {"pair": n, "path2": n, "path3": n, "far": n}. Realized counts
    may undershoot structurally (grid/bipart have no common neighbors —
    girth 4; apol has almost no far pairs) — realized values are reported,
    never requested ones. Structural candidates exclude spanning-forest
    triples (connectivity) and pairs carrying any parallel/reverse triple
    (which would silently upgrade the class to pair_*).
    """
    quotas = dict(quotas or {"pair": 30, "path2": 100, "path3": 100,
                             "far": 100})
    rng = random.Random(seed)
    seen, triples = set(), []
    for tr in all_triples:
        tr = tuple(tr)
        if tr not in seen:
            seen.add(tr)
            triples.append(tr)

    forest = _spanning_forest_pairs(triples)
    adj = defaultdict(set)
    pair_triples = defaultdict(list)     # frozenset pair -> triples on it
    rel_count = defaultdict(int)
    for tr in triples:
        h, r, t = tr
        rel_count[r] += 1
        if h != t:
            adj[h].add(t)
            adj[t].add(h)
            pair_triples[frozenset((h, t))].append(tr)

    pinned_forest = set()
    used_pair = set()
    for tr in triples:
        h, _, t = tr
        pair = frozenset((h, t))
        if pair in forest and pair not in used_pair:
            used_pair.add(pair)
            pinned_forest.add(tr)

    test, test_classes = [], []
    evidence_pinned = set()              # pairs locked into train as evidence
    train_rel_left = dict(rel_count)

    def can_take(tr):
        h, r, t = tr
        pair = frozenset((h, t))
        return (tr not in pinned_forest and pair not in evidence_pinned
                and train_rel_left[r] > min_train_per_rel)

    def take(tr, cls, pin_pairs=()):
        test.append(tr)
        test_classes.append(cls)
        train_rel_left[tr[1]] -= 1
        for p in pin_pairs:
            evidence_pinned.add(p)

    # unique-pair structural candidates (no parallel/reverse triples)
    structural = [tr for tr in triples
                  if len(pair_triples[frozenset((tr[0], tr[2]))]) == 1
                  and tr[0] != tr[2]]
    rng.shuffle(structural)
    taken_pairs = set()

    # 1) far (scarcest on dense families), then path3, then path2
    for cls, want_detour in (("far", 4), ("path3", 3), ("path2", 2)):
        need = quotas.get(cls, 0)
        for tr in structural:
            if need <= 0:
                break
            h, r, t = tr
            pair = frozenset((h, t))
            if pair in taken_pairs or not can_take(tr):
                continue
            d = _pair_detour(adj, h, t, pair)
            if (cls == "far" and d < 4) or (cls != "far" and d != want_detour):
                continue
            pins = []
            if cls == "path2":
                m = next((x for x in adj[h] & adj[t]
                          if frozenset((h, x)) not in taken_pairs
                          and frozenset((x, t)) not in taken_pairs), None)
                if m is None:
                    continue
                pins = [frozenset((h, m)), frozenset((m, t))]
            elif cls == "path3":
                # re-walk one detour-3 path to pin it
                path = None
                for a in adj[h]:
                    if frozenset((h, a)) == pair or frozenset((h, a)) in taken_pairs:
                        continue
                    common = adj[a] & adj[t]
                    b = next((x for x in common
                              if frozenset((a, x)) not in taken_pairs
                              and frozenset((x, t)) not in taken_pairs), None)
                    if b is not None:
                        path = [frozenset((h, a)), frozenset((a, b)),
                                frozenset((b, t))]
                        break
                if path is None:
                    continue
                pins = path
            take(tr, cls, pins)
            taken_pairs.add(pair)
            need -= 1

    # 2) pair class: one direction of a pattern instance, partner pinned
    need = quotas.get("pair", 0)
    pattern_cands = [tr for tr in triples
                     if naming.role_of(tr[1]) in ("symmetric", "inverse")]
    rng.shuffle(pattern_cands)
    held = set(test)
    for tr in pattern_cands:
        if need <= 0:
            break
        partner = _pattern_partner(tr)
        if partner is None or partner not in seen or partner in held:
            continue
        if not can_take(tr) or frozenset((tr[0], tr[2])) in taken_pairs:
            continue
        take(tr, "pair", [frozenset((partner[0], partner[2]))])
        held.add(tr)
        need -= 1

    test_set = set(test)
    train = [tr for tr in triples if tr not in test_set]
    stats = _split_stats(triples, train, test, forest)
    realized = defaultdict(int)
    for c in test_classes:
        realized[c] += 1
    stats.update({
        "protocol": "evidence_aware",
        "evidence": {"requested": quotas, "realized": dict(realized)},
    })
    return {"train": train, "test": test, "test_classes": test_classes,
            "stats": stats}


def _edge_cycle_participation(triples):
    """Per-undirected-edge fundamental-cycle-basis participation count: how
    many cycles of an (arbitrary) nx.cycle_basis the edge sits on. Same
    methodology as evaluation/evaluator.py's closure_diagnostics and
    evaluation/mechanism_probes.py's EdgeCycleVsRank -- the per-instance
    analogue of the paper's beta/|R| reuse index, at edge instead of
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


def _planar_faces(triples):
    """Genuine bounded AND unbounded faces of the graph's undirected
    skeleton, from a real combinatorial planar embedding
    (networkx.check_planarity) -- not the arbitrary spanning-tree-rooted
    nx.cycle_basis every other function in this module (and
    evaluation/mechanism_probes.py) uses. A cycle_basis triangle can be a
    CHORD in a high-degree region (two edges sharing a common neighbor that
    never bound an actual face); a face returned here always does.

    The outer (unbounded) face is deliberately NOT dropped: Proposition
    closure's telescoping argument holds for ANY closed walk, bounded or
    not, so there is no principled reason to exclude it -- and for a
    maximal triangulation (Apollonian, Flip-triangulation) every face,
    including the outer one, has the same length, so there would be no
    reliable way to single it out by size regardless.

    Returns [] if the skeleton isn't planar (shouldn't happen on this
    project's own generated cells, but a real KG merge cell could be).
    Returns a list of (face_vertices_tuple, edge_frozenset) pairs, deduped
    by edge_frozenset (rotation/reflection-invariant), each edge_frozenset a
    frozenset of the face's frozenset({u, v}) boundary edges.
    """
    import networkx as nx
    G = nx.Graph()
    for h, r, t in triples:
        if h != t:
            G.add_edge(h, t)
    is_planar, embedding = nx.check_planarity(G)
    if not is_planar:
        return []
    seen, faces = set(), []
    for u, v in embedding.edges():
        face = embedding.traverse_face(u, v)
        if len(set(face)) != len(face):       # pathological/degenerate walk
            continue
        edges = frozenset(frozenset((face[i], face[(i + 1) % len(face)]))
                          for i in range(len(face)))
        if edges in seen:
            continue
        seen.add(edges)
        faces.append((tuple(face), edges))
    return faces


def face_closure_split(all_triples, quotas=None, min_train_per_rel=1,
                       seed=0):
    """The face-level generalization of the symmetric-pair identity
    (eq:sympair): that identity is the length-2 degenerate case of
    Proposition closure's "one-label extreme" (theory.tex) -- a closed walk
    whose OTHER edges cancel to a single net relation pins the held-out
    edge's relation vector directly. This split holds out one edge of a
    REAL planar face (`_planar_faces`, not a cycle_basis proxy) and tags it
    by how close it sits to that extreme.

    For a candidate face, one boundary edge is held out and the rest are
    pinned into train (so the "premise" — the rest of the walk — is always
    present). Classes:

      mono  -- every OTHER (kept) edge of the face uses the SAME relation.
               The closest realizable approximation to the one-label
               extreme at this face's length: closure pins the held-out
               relation about as tightly as a closed walk this long can.
      poly  -- kept edges span 2+ distinct relations. Closure still
               constrains a WEIGHTED COMBINATION of relation vectors, a
               strictly harder instance of the same mechanism.

    Only unique-pair structural edges are eligible (no parallel/reverse
    triple on that pair -- same filter load_stratified_split uses). A
    face's non-held-out edges are pinned as premise but MAY be shared as
    premise with other already-processed faces (the same premise-sharing
    convention evidence_aware_split's path2 pins use) -- only an edge
    already chosen as someone's own held-out triple, or a spanning-forest
    edge, is off-limits for a NEW held-out choice. Faces are processed in
    random order and don't compete for quota by class -- "mono" instances
    are rare by the generator's own design (it avoids exactly this local
    degeneracy except where load concentrates it), so realized mono counts
    are expected to undershoot severely on low-load families and are
    themselves a reading, not a bug.

    Same connectivity guarantee as every split here. face_len (3, 4, ...)
    is recorded per test triple for further slicing; the requested/realized
    quota keys are "mono"/"poly" only. Returns {"train", "test",
    "test_classes", "test_face_lens", "stats"}; stats["face"] holds
    {"requested", "realized", "n_faces_found"}.
    """
    quotas = dict(quotas or {"mono": 60, "poly": 120})
    rng = random.Random(seed)
    seen, triples = set(), []
    for tr in all_triples:
        tr = tuple(tr)
        if tr not in seen:
            seen.add(tr)
            triples.append(tr)

    forest = _spanning_forest_pairs(triples)
    pair_triples = defaultdict(list)
    rel_count = defaultdict(int)
    edge_triple = {}                          # unique-pair edge -> its one triple
    for tr in triples:
        h, r, t = tr
        rel_count[r] += 1
        if h != t:
            pair = frozenset((h, t))
            pair_triples[pair].append(tr)

    pinned_forest = set()
    used_pair = set()
    for tr in triples:
        h, _, t = tr
        pair = frozenset((h, t))
        if pair in forest and pair not in used_pair:
            used_pair.add(pair)
            pinned_forest.add(tr)
    for pair, cands in pair_triples.items():
        if len(cands) == 1:
            edge_triple[pair] = cands[0]

    faces = _planar_faces(triples)
    rng.shuffle(faces)

    test, test_classes, test_face_lens = [], [], []
    train_rel_left = dict(rel_count)
    # held_out_edges: edges already committed to test -- a face's PREMISE
    # edges must avoid these (a premise can't secretly be missing from
    # train). locked: held_out_edges plus every edge that must never be
    # newly held out -- spanning-forest edges (connectivity) plus every
    # edge already relied on as SOMEONE's premise. Only the edge about to
    # be newly held out must avoid `locked` (can't retroactively remove a
    # premise or a forest edge); premise sharing across different held-out
    # instances is deliberately allowed (same convention
    # evidence_aware_split's path2 premise pins already use) -- it costs
    # strict test-instance independence but the alternative was a handful
    # of usable faces on every family except apol/triflip.
    held_out_edges = set()
    locked = {frozenset((h, t)) for h, _, t in pinned_forest}
    rel_floor_ok = lambda r: train_rel_left[r] > min_train_per_rel  # noqa: E731

    need = dict(quotas)
    for face_verts, face_edges in faces:
        if all(v <= 0 for v in need.values()):
            break
        if not all(e in edge_triple for e in face_edges):
            continue                          # a boundary edge isn't a unique-pair structural edge
        if any(e in held_out_edges for e in face_edges):
            continue                          # a premise edge is missing from train
        candidates = [e for e in face_edges
                     if e not in locked and rel_floor_ok(edge_triple[e][1])]
        if not candidates:
            continue

        held_edge = rng.choice(candidates)
        held_tr = edge_triple[held_edge]
        kept_rels = {edge_triple[e][1] for e in face_edges if e != held_edge}
        cls = "mono" if len(kept_rels) == 1 else "poly"
        if need.get(cls, 0) <= 0:
            continue

        test.append(held_tr)
        test_classes.append(cls)
        test_face_lens.append(len(face_verts))
        train_rel_left[held_tr[1]] -= 1
        held_out_edges.add(held_edge)
        locked.add(held_edge)
        for e in face_edges:                  # rest of the walk stays in train,
            if e != held_edge:                # available as premise for others too
                locked.add(e)
        need[cls] -= 1

    test_set = set(test)
    train = [tr for tr in triples if tr not in test_set]
    stats = _split_stats(triples, train, test, forest)
    realized = defaultdict(int)
    for c in test_classes:
        realized[c] += 1
    stats.update({
        "protocol": "face_closure",
        "face": {"requested": quotas, "realized": dict(realized),
                 "n_faces_found": len(faces)},
    })
    return {"train": train, "test": test, "test_classes": test_classes,
            "test_face_lens": test_face_lens, "stats": stats}


def load_stratified_split(all_triples, quotas=None, min_train_per_rel=1,
                          seed=0):
    """The generalization-side analogue of the reuse-index vocabulary sweep
    (Section res-dose): instead of drawing the test set by structural
    distance (evidence_aware_split's path2/path3/far) or by pattern role
    alone (pattern_aware_split), it draws by each candidate edge's CYCLIC
    LOAD -- its fundamental-cycle-basis participation count, the per-edge
    analogue of the closed-walk condition Proposition 1 / Lemma 2 attribute
    the realization deficit to (evaluator.closure_diagnostics'
    `participation`). Same return shape as evidence_aware_split.

    Classes:
      high  -- unique-pair structural edges (no parallel/reverse triple, so
               the held-out triple isn't trivially recoverable from a
               same-pair partner) at or above the graph's own realized
               top-tercile participation threshold.
      low   -- same, but at or below the bottom-tercile threshold. Not a
               participation==0 test: a non-forest structural edge
               participates in >=1 basis cycle almost always (0 is
               essentially a bridge, already excluded via the
               spanning-forest pin), so the bottom tercile of the realized
               distribution is the "low load" class, not an absolute floor.
      pair  -- one direction of a symmetric/inverse instance, partner pinned
               into train (evidence_aware_split's own pair class, reused
               unchanged) -- the label-splitting intervention's
               generalization-side control (Section res-symmetric).

    Same connectivity guarantee as every other split here (spanning forest
    pinned into train). Realized counts, not requested ones, are what the
    caller should report -- a family with few or no high/low-participation
    unique-pair edges (the tree control realizes both at 0; K4-saturated
    families have almost no zero-participation non-forest edges) undershoots
    the quota by construction, itself a finding about which families this
    split can even test (mirrors generate_evidence_splits.py's undershoot
    note).

    stats["load"] holds {"requested", "realized", "participation_threshold"}.
    """
    quotas = dict(quotas or {"high": 100, "low": 100, "pair": 30})
    rng = random.Random(seed)
    seen, triples = set(), []
    for tr in all_triples:
        tr = tuple(tr)
        if tr not in seen:
            seen.add(tr)
            triples.append(tr)

    forest = _spanning_forest_pairs(triples)
    participation = _edge_cycle_participation(triples)
    pair_triples = defaultdict(list)
    rel_count = defaultdict(int)
    for tr in triples:
        h, r, t = tr
        rel_count[r] += 1
        if h != t:
            pair_triples[frozenset((h, t))].append(tr)

    pinned_forest = set()
    used_pair = set()
    for tr in triples:
        h, _, t = tr
        pair = frozenset((h, t))
        if pair in forest and pair not in used_pair:
            used_pair.add(pair)
            pinned_forest.add(tr)

    structural = [tr for tr in triples
                  if tr[0] != tr[2]
                  and len(pair_triples[frozenset((tr[0], tr[2]))]) == 1
                  and tr not in pinned_forest]
    loads = sorted(participation.get(frozenset((tr[0], tr[2])), 0)
                   for tr in structural)
    # non-forest structural edges participate in >=1 basis cycle almost
    # always (a bridge has 0 and is already excluded via pinned_forest), so
    # "low" is the bottom tercile of the realized distribution, not a
    # participation==0 test -- that class is structurally near-empty on
    # every cyclic family (confirmed empirically: apol/grid/triflip all
    # realize 0 at a hard 0 threshold).
    threshold_hi = loads[int(0.67 * (len(loads) - 1))] if loads else 0
    threshold_lo = loads[int(0.33 * (len(loads) - 1))] if loads else 0

    test, test_classes = [], []
    evidence_pinned = set()
    train_rel_left = dict(rel_count)

    def can_take(tr):
        h, r, t = tr
        pair = frozenset((h, t))
        return (tr not in pinned_forest and pair not in evidence_pinned
                and train_rel_left[r] > min_train_per_rel)

    def take(tr, cls):
        test.append(tr)
        test_classes.append(cls)
        train_rel_left[tr[1]] -= 1
        evidence_pinned.add(frozenset((tr[0], tr[2])))

    rng.shuffle(structural)
    for cls, want in (("high", lambda l: l >= threshold_hi),
                      ("low", lambda l: l <= threshold_lo)):
        need = quotas.get(cls, 0)
        for tr in structural:
            if need <= 0:
                break
            pair = frozenset((tr[0], tr[2]))
            if not can_take(tr) or not want(participation.get(pair, 0)):
                continue
            take(tr, cls)
            need -= 1

    need = quotas.get("pair", 0)
    pattern_cands = [tr for tr in triples
                     if naming.role_of(tr[1]) in ("symmetric", "inverse")]
    rng.shuffle(pattern_cands)
    held = set(test)
    for tr in pattern_cands:
        if need <= 0:
            break
        partner = _pattern_partner(tr)
        if partner is None or partner not in seen or partner in held:
            continue
        if not can_take(tr) or frozenset((tr[0], tr[2])) in evidence_pinned:
            continue
        take(tr, "pair")
        evidence_pinned.add(frozenset((partner[0], partner[2])))
        held.add(tr)
        need -= 1

    test_set = set(test)
    train = [tr for tr in triples if tr not in test_set]
    stats = _split_stats(triples, train, test, forest)
    realized = defaultdict(int)
    for c in test_classes:
        realized[c] += 1
    stats.update({
        "protocol": "load_stratified",
        "load": {"requested": quotas, "realized": dict(realized),
                 "participation_thresholds": {"low": threshold_lo,
                                              "high": threshold_hi}},
    })
    return {"train": train, "test": test, "test_classes": test_classes,
            "stats": stats}


def dose_matched_split(point_triples, quotas=None, min_train_per_rel=1,
                       seed=0):
    """ONE held-out edge set, applied identically at every point of a
    vocabulary sweep -- the generalization-side twin of the reuse-index dial
    behind Section res-dose.

    Every other split here draws its test set from a single graph, which
    makes the load covariate a WITHIN-graph contrast between buckets, and
    both scenarios 1 and 2 were confounded by the role mix that contrast
    carries. The vocabulary sweep moves load BETWEEN graphs instead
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


def _comp_conclusions(triples, comp_rules):
    """For each rule ``(head, (b1, b2, ...))`` meaning
    b1(X,Y1) ∧ b2(Y1,Y2) ∧ ... → head(X,Z): map each conclusion triple
    ``(a, head, c)`` present in `triples` to one witnessing premise path
    (list of directed premise triples), or omit it if no path exists.
    S8's CPR-style machinery ("Less is MuRE" §5.2): the conclusion is
    LOGICALLY entailed, unlike path2's bare structural evidence."""
    out_edges = defaultdict(list)                 # (h, r) -> [t, ...]
    for h, r, t in triples:
        out_edges[(h, r)].append(t)

    def find_path(a, body, c):
        if not body:
            return [] if a == c else None
        r0, rest = body[0], body[1:]
        for mid in out_edges.get((a, r0), ()):
            tail = find_path(mid, rest, c)
            if tail is not None:
                return [(a, r0, mid)] + tail
        return None

    conclusions = {}
    for head, body in comp_rules:
        body = tuple(body)
        for tr in triples:
            a, r, c = tr
            if r != head or tr in conclusions:
                continue
            path = find_path(a, body, c)
            if path:
                conclusions[tr] = path
    return conclusions


def evidence_aware_split_with_rules(all_triples, quotas=None,
                                    comp_rules=(), min_train_per_rel=1,
                                    seed=0):
    """`evidence_aware_split` plus a **comp** quota (S8, the CPR-style
    conclusion holdout): hold out a triple entailed by a declared
    composition rule, pinning one witnessing premise path into train.
    ``comp_rules`` is a list of ``(head_relation, [body_relations...])``.

    comp vs path2 is the designed contrast the base split cannot make:
    same 2-hop structural evidence, with vs without a governing rule —
    separating logical entailment from bare structural evidence. A
    designed 'comp' triple with a length-2 body post-hoc classifies as
    path2 (length ≥3 bodies as 'far'); the manifest's designed label is
    authoritative. Cells without materialized rules realize comp=0.

    Selection order puts comp first (its candidates are the scarcest and
    most specific), then delegates the remaining quotas to
    `evidence_aware_split` on the reduced candidate space by pinning
    comp's premise pairs before the base pass runs.
    """
    quotas = dict(quotas or {})
    n_comp = quotas.pop("comp", 0)
    rng = random.Random(seed)

    seen, triples = set(), []
    for tr in all_triples:
        tr = tuple(tr)
        if tr not in seen:
            seen.add(tr)
            triples.append(tr)

    comp_test, comp_pinned_pairs = [], set()
    if n_comp and comp_rules:
        forest = _spanning_forest_pairs(triples)
        pair_triples = defaultdict(list)
        for tr in triples:
            if tr[0] != tr[2]:
                pair_triples[frozenset((tr[0], tr[2]))].append(tr)
        pinned_forest = set()
        used_pair = set()
        for tr in triples:
            pair = frozenset((tr[0], tr[2]))
            if pair in forest and pair not in used_pair:
                used_pair.add(pair)
                pinned_forest.add(tr)
        conclusions = _comp_conclusions(triples, comp_rules)
        cands = sorted(conclusions)
        rng.shuffle(cands)
        for tr in cands:
            if len(comp_test) >= n_comp:
                break
            pair = frozenset((tr[0], tr[2]))
            if (tr in pinned_forest or len(pair_triples[pair]) != 1
                    or pair in comp_pinned_pairs):
                continue
            premise_pairs = [frozenset((p[0], p[2]))
                             for p in conclusions[tr]]
            if pair in premise_pairs:
                continue
            comp_test.append(tr)
            comp_pinned_pairs.update(premise_pairs)

    remaining = [tr for tr in triples if tr not in set(comp_test)]
    base = evidence_aware_split(remaining, quotas=quotas,
                                min_train_per_rel=min_train_per_rel,
                                seed=seed)
    # comp premise pairs must survive into train: drop any base test
    # triple that sits on a pinned premise pair (rare; report the count)
    dropped = 0
    test, classes = list(comp_test), ["comp"] * len(comp_test)
    for tr, c in zip(base["test"], base["test_classes"]):
        if frozenset((tr[0], tr[2])) in comp_pinned_pairs:
            dropped += 1
            continue
        test.append(tr)
        classes.append(c)
    test_set = set(test)
    train = [tr for tr in triples if tr not in test_set]

    stats = _split_stats(triples, train, test,
                         _spanning_forest_pairs(triples))
    realized = defaultdict(int)
    for c in classes:
        realized[c] += 1
    stats.update({
        "protocol": "evidence_aware_with_rules",
        "evidence": {"requested": {**quotas, "comp": n_comp},
                     "realized": dict(realized),
                     "base_test_dropped_for_comp_pins": dropped},
    })
    return {"train": train, "test": test, "test_classes": classes,
            "stats": stats}
