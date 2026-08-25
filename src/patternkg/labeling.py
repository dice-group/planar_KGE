"""Stage 2 — typed labeling: pattern injection + background fill.

Passes over disjoint, shrinking edge pools (no edge receives two roles):
  1. cardinality (1-N, N-1, N-N)  — consumes hub-incident edges;
                                     delta-exempt by definition
  2. symmetry / inversion         — edge-local, uniform remaining edges
  3. background fill              — flatness-interpolated class-conditional,
                                     delta-safe, surjective dealing

Every emitted triple carries a role tag: base | implied | hub_edge |
background. Composition/transitive injection (Theorem 1 doesn't need them —
they demonstrate the orthogonal T2/T5 mechanisms) has been dropped from this
minimal build; see the full patternkg/labeling.py for that machinery.
"""

import math
import random
from dataclasses import dataclass, field

from . import naming


def _edge_cycle_participation(pool):
    """Fundamental-cycle-basis participation per edge, on the graph induced
    by `pool` (a set of frozenset({u, v}) edges) -- same methodology as
    evaluation/evaluator.py's closure_diagnostics, but keyed by edge instead
    of aggregated by relation, so individual candidate edges can be ranked
    against each other for placement (item B)."""
    import networkx as nx
    G = nx.Graph()
    for e in pool:
        u, v = tuple(e)
        G.add_edge(u, v)
    scores = {e: 0 for e in pool}
    for cyc in nx.cycle_basis(G):
        k = len(cyc)
        for i in range(k):
            e = frozenset((cyc[i], cyc[(i + 1) % k]))
            if e in scores:
                scores[e] += 1
    return scores


def _gini(counts_asc):
    """Standard Gini coefficient of a non-negative, ascending-sorted count
    vector. 0 = perfectly even, ->1 = maximally concentrated."""
    n, total = len(counts_asc), sum(counts_asc)
    if n == 0 or total == 0:
        return 0.0
    return sum((2 * (i + 1) - n - 1) * c
              for i, c in enumerate(counts_asc)) / (n * total)


def _zipf_stats(usage):
    counts = sorted((c for c in usage.values() if c > 0), reverse=True)
    R, total = len(counts), sum(usage.values())
    if not counts:
        return {"zipf_s_realized": 0.0, "zipf_r2": 0.0, "effective_R_bg": 0.0,
                "freq_gini": 0.0, "freq_max_over_med": 0.0}
    gini = _gini(list(reversed(counts)))
    med = counts[R // 2]
    max_over_med = counts[0] / med if med else 0.0
    H = -sum((c / total) * math.log(c / total) for c in counts)
    eff = math.exp(H)
    if R < 3:
        return {"zipf_s_realized": 0.0, "zipf_r2": 0.0,
                "effective_R_bg": round(eff, 2), "freq_gini": round(gini, 4),
                "freq_max_over_med": round(max_over_med, 3)}
    xs = [math.log(i + 1) for i in range(R)]
    ys = [math.log(c) for c in counts]
    mx, my = sum(xs) / R, sum(ys) / R
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    yhat = [slope * (x - mx) + my for x in xs]
    ss_res = sum((y - h) ** 2 for y, h in zip(ys, yhat))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
    return {"zipf_s_realized": round(-slope, 3), "zipf_r2": round(r2, 3),
            "effective_R_bg": round(eff, 2), "freq_gini": round(gini, 4),
            "freq_max_over_med": round(max_over_med, 3)}


@dataclass
class Signature:
    """Declared relation vocabulary. |R| = n_background + patterned names."""
    n_background: int = 20
    n_sym: int = 0
    n_inv: int = 2
    n_card_1n: int = 1
    n_card_n1: int = 1
    n_card_nn: int = 1
    n_classes: int = 8
    band_width: int = 3

    def background(self):
        return [naming.rel_background(i) for i in range(self.n_background)]

    def all_relations(self):
        rels = self.background()
        rels += [naming.rel_symmetric(i) for i in range(self.n_sym)]
        for i in range(self.n_inv):
            rels += list(naming.rel_inverse(i))
        rels += [naming.rel_cardinality("1N", i) for i in range(self.n_card_1n)]
        rels += [naming.rel_cardinality("N1", i) for i in range(self.n_card_n1)]
        rels += [naming.rel_cardinality("NN", i) for i in range(self.n_card_nn)]
        return rels

    @property
    def size(self):
        return len(self.all_relations())


@dataclass
class Knobs:
    rho_sym: float = 0.0
    rho_inv: float = 0.05
    rho_card: float = 0.15
    phi: float = 0.0          # flatness: 0 structured, 1 generic
    delta_safe: bool = True   # background relations never repeat at a vertex
    surjective: bool = True   # deal background relations evenly
    inv_placement: str = "random"   # "random" (default, matches every
                              # existing cell byte-for-byte) or "stratified"
                              # (item B of the mediation-chain plan): half
                              # the inverse instances placed on the highest
                              # fundamental-cycle-participation edges of the
                              # remaining pool, half on the lowest, instead
                              # of a uniform shuffle -- turns "where does
                              # this instance land" from an accident of the
                              # RNG into a controlled factor, read back per
                              # instance via the registry's "placement" tag.
    mono_cycle_frac: float = 0.0    # T1b dial: fraction of the background
                              # pool's fundamental cycle basis relabeled
                              # monochromatically (every edge of a selected
                              # cycle gets the SAME background relation,
                              # oriented consistently around the cycle -- the
                              # tight case of T1: k*rho ~ 0 forces
                              # ||rho|| <= eps regardless of d or k). Cycles
                              # are drawn from a shuffled basis and only
                              # taken whole (skipped if any edge was already
                              # consumed), so the realized fraction can
                              # undershoot on bases with heavy edge sharing
                              # -- read realized["mono_cycle_frac_realized"],
                              # not the request. Relations are dealt to
                              # cycles round-robin from the background
                              # vocabulary and their usage counts carry into
                              # the surjective background fill, so relation
                              # FREQUENCIES stay roughly even while cyclic
                              # load concentrates -- the same
                              # frequency-fixed causal design as the parent
                              # repo's ConcentrateLoad. 0.0 (default) is
                              # byte-identical to before: the pass consumes
                              # no RNG when off.
    bg_zipf_alpha: float = 0.0      # R6 dial: background relation-frequency
                              # skew, independent of load. Background
                              # relations are ranked by declaration order
                              # (rB000, rB001, ...) and given a fixed weight
                              # w_i = (i+1)^-alpha; pass 3's surjective
                              # dealing becomes weighted-deficit ("pick the
                              # admissible relation with the smallest
                              # usage/weight so far") instead of plain
                              # round-robin. beta, R_declared, and which
                              # edges are background (hence cycle geometry
                              # -- L_2(r) per instance edge) are UNCHANGED;
                              # only the realized per-relation triple counts
                              # skew. 0.0 (default) gives weight=1 for every
                              # relation, so usage/weight == usage exactly
                              # (same float value, same tie-break by name)
                              # -- byte-identical to before.


@dataclass
class Triple:
    h: str
    r: str
    t: str
    tag: str
    pattern_id: int = -1

    def line(self):
        return f"{self.h}\t{self.r}\t{self.t}"


@dataclass
class LabeledKG:
    triples: list
    registry: list
    realized: dict
    violations: dict = field(default_factory=dict)


class Labeler:
    def __init__(self, signature: Signature, knobs: Knobs):
        self.sig = signature
        self.knobs = knobs

    def label(self, G, topo: dict, seed: int) -> LabeledKG:
        rng = random.Random(seed)
        ename = {v: naming.entity(v) for v in G.nodes()}
        pool = set(frozenset(e) for e in G.edges())
        m = len(pool)
        triples, registry = [], []
        pid = 0

        # ---- pass 1: cardinality (delta-exempt by definition)
        card_budget = int(self.knobs.rho_card * m)
        kinds = []
        if self.sig.n_card_1n:
            kinds.append("1N")
        if self.sig.n_card_n1:
            kinds.append("N1")
        if self.sig.n_card_nn:
            kinds.append("NN")
        hubs = sorted(topo["hubs"], key=lambda v: -G.degree(v))
        used_card, k_i = 0, 0
        if "NN" in kinds:
            for i, h1 in enumerate(hubs):
                if used_card >= card_budget:
                    break
                for h2 in hubs[i + 1:]:
                    shared = [w for w in set(G[h1]) & set(G[h2])
                              if frozenset((h1, w)) in pool
                              and frozenset((h2, w)) in pool]
                    if len(shared) >= 2:
                        r = naming.rel_cardinality("NN", k_i % self.sig.n_card_nn)
                        inst = []
                        for w in shared:
                            inst.append(Triple(ename[h1], r, ename[w], "hub_edge", pid))
                            inst.append(Triple(ename[h2], r, ename[w], "hub_edge", pid))
                            pool -= {frozenset((h1, w)), frozenset((h2, w))}
                            used_card += 2
                        triples += inst
                        registry.append({"pattern": "cardinality_NN", "id": pid,
                                         "hubs": [ename[h1], ename[h2]],
                                         "triples": [[t.h, t.r, t.t, t.tag] for t in inst]})
                        pid += 1
                        k_i += 1
                        break
        for h in hubs:
            if used_card >= card_budget:
                break
            leaves = [w for w in G[h] if frozenset((h, w)) in pool]
            if len(leaves) < 2:
                continue
            kind = kinds[k_i % len(kinds)] if kinds else None
            if kind == "NN":
                kind = kinds[(k_i + 1) % len(kinds)]
            if kind is None:
                break
            n_rel = self.sig.n_card_1n if kind == "1N" else self.sig.n_card_n1
            r = naming.rel_cardinality(kind, k_i % max(n_rel, 1))
            inst = []
            for w in leaves:
                if used_card >= card_budget and len(inst) >= 2:
                    break
                if kind == "1N":
                    inst.append(Triple(ename[h], r, ename[w], "hub_edge", pid))
                else:
                    inst.append(Triple(ename[w], r, ename[h], "hub_edge", pid))
                pool.discard(frozenset((h, w)))
                used_card += 1
            triples += inst
            registry.append({"pattern": f"cardinality_{kind}", "id": pid,
                             "hub": ename[h],
                             "triples": [[t.h, t.r, t.t, t.tag] for t in inst]})
            pid += 1
            k_i += 1

        # ---- pass 2: symmetry / inversion (edge-local)
        remaining = list(pool)
        rng.shuffle(remaining)
        n_sym_e = int(self.knobs.rho_sym * m) if self.sig.n_sym else 0
        n_inv_e = int(self.knobs.rho_inv * m) if self.sig.n_inv else 0
        cursor = 0
        for i in range(min(n_sym_e, len(remaining) - cursor)):
            u, v = tuple(remaining[cursor])
            r = naming.rel_symmetric(i % self.sig.n_sym)
            inst = [Triple(ename[u], r, ename[v], "base", pid),
                    Triple(ename[v], r, ename[u], "implied", pid)]
            triples += inst
            registry.append({"pattern": "symmetric", "id": pid,
                             "triples": [[t.h, t.r, t.t, t.tag] for t in inst]})
            pool.discard(remaining[cursor])
            cursor += 1
            pid += 1
        avail = remaining[cursor:]
        if self.knobs.inv_placement == "stratified" and n_inv_e > 0 and avail:
            # item B: half the instances on the highest-cycle-participation
            # edges of the remaining pool, half on the lowest, instead of a
            # uniform shuffle. Scored on the pool as it stands now (post
            # cardinality/symmetric consumption), since that's the graph
            # inverse instances actually compete over.
            scores = _edge_cycle_participation(pool)
            avail_sorted = sorted(avail, key=lambda e: scores.get(e, 0), reverse=True)
            n_take = min(n_inv_e, len(avail_sorted))
            n_high = n_take // 2
            n_low = n_take - n_high
            ordered = ([(e, "high") for e in avail_sorted[:n_high]] +
                      [(e, "low") for e in avail_sorted[len(avail_sorted) - n_low:]])
        else:
            ordered = [(e, None) for e in avail[:n_inv_e]]

        for i, (e, placement) in enumerate(ordered):
            u, v = tuple(e)
            r, r_inv = naming.rel_inverse(i % self.sig.n_inv)
            inst = [Triple(ename[u], r, ename[v], "base", pid),
                    Triple(ename[v], r_inv, ename[u], "implied", pid)]
            triples += inst
            entry = {"pattern": "inverse", "id": pid,
                    "triples": [[t.h, t.r, t.t, t.tag] for t in inst]}
            if placement is not None:
                entry["placement"] = placement
                entry["cycle_participation"] = scores[e]
            registry.append(entry)
            pool.discard(e)
            pid += 1

        # ---- pass 2b: monochromatic cycle relabeling (T1b dial)
        # bg bookkeeping is created here (consuming no RNG) so mono usage
        # counts carry into pass 3's surjective dealing.
        bg = self.sig.background()
        n_bg = len(bg)
        usage = {r: 0 for r in bg}
        used_at = {v: set() for v in G.nodes()}   # delta-safety bookkeeping
        n_basis_cycles, n_mono_cycles, n_mono_edges = 0, 0, 0
        if self.knobs.mono_cycle_frac > 0 and pool and n_bg:
            import networkx as nx
            Gp = nx.Graph()
            for e in pool:
                Gp.add_edge(*tuple(e))
            basis = nx.cycle_basis(Gp)
            n_basis_cycles = len(basis)
            rng.shuffle(basis)
            n_target = int(round(self.knobs.mono_cycle_frac * n_basis_cycles))
            for cyc in basis:
                if n_mono_cycles >= n_target:
                    break
                edges = [frozenset((cyc[i], cyc[(i + 1) % len(cyc)]))
                         for i in range(len(cyc))]
                if any(e not in pool for e in edges):
                    continue          # taken whole or not at all (see Knobs)
                r = bg[n_mono_cycles % n_bg]
                inst = []
                for i in range(len(cyc)):
                    u, v = cyc[i], cyc[(i + 1) % len(cyc)]
                    inst.append(Triple(ename[u], r, ename[v], "background", pid))
                    usage[r] += 1
                    used_at[u].add(r)
                    used_at[v].add(r)
                pool -= set(edges)
                triples += inst
                registry.append({"pattern": "mono_cycle", "id": pid,
                                 "relation": r, "length": len(cyc),
                                 "triples": [[t.h, t.r, t.t, t.tag] for t in inst]})
                n_mono_cycles += 1
                n_mono_edges += len(cyc)
                pid += 1

        # ---- pass 3: background fill
        bg_weight = {r: (i + 1) ** -self.knobs.bg_zipf_alpha
                    for i, r in enumerate(bg)}
        classes = {v: rng.randrange(self.sig.n_classes) for v in G.nodes()}
        delta_violations = 0
        edges = list(pool)
        rng.shuffle(edges)
        for e in edges:
            u, v = tuple(e)
            if rng.random() < 0.5:
                u, v = v, u
            ci, cj = classes[u], classes[v]
            if rng.random() >= self.knobs.phi:      # structured draw
                start = (ci * 31 + cj * 7) % n_bg
                cands = [bg[(start + k) % n_bg]
                         for k in range(min(self.sig.band_width, n_bg))]
            else:                                    # generic draw
                cands = bg
            if self.knobs.delta_safe:
                admissible = [r for r in cands
                              if r not in used_at[u] and r not in used_at[v]]
                if not admissible:                   # relax band, keep safety
                    admissible = [r for r in bg
                                  if r not in used_at[u] and r not in used_at[v]]
                if not admissible:                   # unavoidable violation
                    admissible = cands
                    delta_violations += 1
            else:
                admissible = cands
            if self.knobs.surjective:
                r = min(admissible, key=lambda x: (usage[x] / bg_weight[x], x))
            else:
                r = rng.choice(admissible)
            usage[r] += 1
            used_at[u].add(r)
            used_at[v].add(r)
            triples.append(Triple(ename[u], r, ename[v], "background"))

        realized = {
            "m": m,
            "n_triples": len(triples),
            "rho_card": round(used_card / m, 4),
            "rho_sym": round(n_sym_e / m, 4),
            "rho_inv": round(n_inv_e / m, 4),
            "R_declared": self.sig.size,
            "R_used": len(set(t.r for t in triples)),
            "background_used": len([r for r, c in usage.items() if c > 0]),
            **_zipf_stats(usage),
        }
        if self.knobs.mono_cycle_frac > 0:
            # delta-safety is violated on purpose along mono cycles (same
            # relation at every cycle vertex) -- a declared knob effect like
            # rho_card's exemption, reported here rather than counted in
            # violations.delta_unavoidable.
            realized.update({
                "n_basis_cycles": n_basis_cycles,
                "n_mono_cycles": n_mono_cycles,
                "n_mono_edges": n_mono_edges,
                "mono_cycle_frac_realized": round(
                    n_mono_cycles / n_basis_cycles, 4) if n_basis_cycles else 0.0,
                "mono_relations": sorted({e["relation"] for e in registry
                                          if e["pattern"] == "mono_cycle"}),
            })
        return LabeledKG(triples=triples, registry=registry, realized=realized,
                         violations={"delta_unavoidable": delta_violations})


def background_count_for_cf(beta: int, cf_target: float, n_patterned: int,
                            usable_slots: int | None = None) -> int:
    """kappa dial: size |R| so collapse_fraction = kappa/|R| hits cf_target.

    kappa = min(beta, |R_used|), and |R_used| is capped by the number of
    usable slots (expected background edges + patterned names): a relation
    can only be 'used' if some triple carries it. On beta-dense families the
    slot cap binds before beta does, so the dial must target
    cap = min(beta, usable_slots), not beta itself.
    """
    cap = beta if usable_slots is None else min(beta, usable_slots)
    r_total = max(int(round(cap / max(cf_target, 1e-9))), 1)
    return max(r_total - n_patterned, 1)
