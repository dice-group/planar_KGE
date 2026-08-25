#!/usr/bin/env python3
"""closure_measurements.py -- the two direct measurements the theory section
currently only infers from rankings.

(A) residual epsilon.  Theorems 3.1/3.4/3.6 constrain "epsilon-solutions", but
    training minimises a ranking loss, not the max residual.  This script
    measures, per trained checkpoint, the actual residual distribution
    ||T_r(h) - t|| over the training triples, so epsilon can be reported rather
    than assumed.  Only the transport geometries have a residual at all; the
    untargeted scores (DistMult, ComplEx) are skipped by construction, which is
    Proposition 3.3(iv) restated as a measurement.

(B) relation norm vs cyclic load.  Theorem 3.4 says the ceiling on ||r||
    tightens with r's signed multiplicity on a cycle and loosens with the number
    of distinct labels on that cycle.  This script computes, per relation, the
    slot-weighted load

        load(r) = sum_{C in basis, r in l(C)} |mu_C(r)| / |l(C)|

    over a fundamental cycle basis of the skeleton, and pairs it with the
    trained ||r||, normalised within a run so models are comparable.  The
    prediction is a negative rank correlation for the collapse class and none
    for the immune class.

dicee parameter conventions (checked against dicee 0.3.3 sources; getting these
wrong silently measures the wrong tensor):
  TransE   relation_embeddings            = r
  TransH   relation_embeddings            = w_r, the UNIT-NORM hyperplane normal
           relation_normal_translations   = r_d, the in-hyperplane translation
  MuRE     relation_embeddings            = D_r, the diagonal scaling
           relation_translations          = r
  RotatE   relation_embeddings            = phases theta, |r_j| = 1 by
                                            construction, so ||r|| is pinned
                                            and only the residual is meaningful

Usage:
    .venv/bin/python src/evaluation/closure_measurements.py \
        [--runs Experiments/paper] [--out paper_exp/10_closure_measurements]
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]

# family cell dir <- the run-name prefix used in Experiments/paper
CELLS = {
    "tree_n1000": "tree_n1000",
    "serpar_n1000": "serpar_n1000",
    "outer_n1000_cf1.0": "outer_n1000_cf1.0",
    "grid_r32_c32": "grid_r32_c32",
    "bipart_n1000": "bipart_n1000",
    "triflip_n1000_fpe10": "triflip_n1000_fpe10",
    "apol_n1000": "apol_n1000",
}
FAMILY_NAME = {
    "tree_n1000": "Tree",
    "serpar_n1000": "Series-parallel",
    "outer_n1000_cf1.0": "Outerplanar",
    "grid_r32_c32": "Grid",
    "bipart_n1000": "Bipartite",
    "triflip_n1000_fpe10": "Flip-triangulation",
    "apol_n1000": "Apollonian",
}
TRANSPORT = ("TransE", "TransH", "MuRE", "RotatE")
UNTARGETED = ("DistMult", "ComplEx")
CLASS = {"TransE": "collapse", "TransH": "collapse", "RotatE": "bounded",
         "MuRE": "escape", "DistMult": "immune", "ComplEx": "immune"}


# ----------------------------------------------------------------- checkpoints
def load_state(run):
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    return ck if isinstance(ck, dict) else ck.state_dict()


def idx_map(path, key_col=1):
    """dicee writes '<idx>,<name>' with a header line."""
    out = {}
    with open(path) as f:
        next(f)
        for line in f:
            idx, name = line.rstrip("\n").split(",", 1)
            out[name] = int(idx)
    return out


def transport_residuals(model, state, triples, self_candidate=False):
    """||T_r(h) - t|| per training triple, in the geometry's own metric.

    With self_candidate=True the tail is replaced by the head, giving
    ||T_r(h) - h||: the score the query's own entity receives as a candidate
    answer.  For an additive transport this reduces to ||r|| (Theorem 3.6), but
    for RotatE and MuRE it depends on h, so the general form is the one that
    can be compared across geometries.
    """
    E = state["entity_embeddings.weight"]
    h, r, t = triples[:, 0], triples[:, 1], triples[:, 2]
    if self_candidate:
        t = h
    eh, et = E[h], E[t]
    if model == "TransE":
        pred = eh + state["relation_embeddings.weight"][r]
    elif model == "TransH":
        w = torch.nn.functional.normalize(state["relation_embeddings.weight"], dim=1)[r]
        rd = state["relation_normal_translations.weight"][r]
        # project both endpoints onto the relation hyperplane, then translate
        eh = eh - (w * eh).sum(1, keepdim=True) * w
        et = et - (w * et).sum(1, keepdim=True) * w
        pred = eh + rd
    elif model == "MuRE":
        pred = eh * state["relation_embeddings.weight"][r] \
            + state["relation_translations.weight"][r]
    elif model == "RotatE":
        # dicee's RotatE stores an entity as [real (d/2) | imag (d/2)] and
        # rotates with ent_emb[:, :half] / ent_emb[:, half:] (models/complex.py,
        # RotatE._rotate). An interleaved 0::2/1::2 split has the same shape and
        # raises nothing, but pairs the wrong components and puts the residual
        # at the entity scale for a model that fits the graph -- fixed here.
        theta = state["relation_embeddings.weight"][r]
        half = eh.shape[1] // 2
        hre, him = eh[:, :half], eh[:, half:]
        c, s = torch.cos(theta), torch.sin(theta)
        pred = torch.cat((hre * c - him * s, hre * s + him * c), dim=1)
    else:
        return None
    return torch.linalg.norm(pred - et, dim=1)


def entity_scale(model, state, triples):
    """Per-triple length scale of the space the residual is measured in.

    For every geometry but TransH this is the global entity scale: the mean
    distance of an entity embedding from the entity centroid. TransH's
    residual, however, lives in the relation's hyperplane -- transport_
    residuals projects both endpoints -- so it is measured in d-1 dimensions
    and is smaller by construction. Normalising it by the *unprojected*
    scale therefore deflates TransH's relative residual twice over (the
    hyperplane is also where its embeddings are smaller). We instead give
    each triple the scale of the entity cloud projected onto its own
    relation's hyperplane, which is the space its residual is measured in,
    making the ratio comparable with the other transports.
    """
    E = state["entity_embeddings.weight"]
    if model != "TransH":
        s = float(torch.linalg.norm(E - E.mean(0), dim=1).mean())
        return torch.full((len(triples),), s), s
    w = torch.nn.functional.normalize(state["relation_embeddings.weight"], dim=1)
    scales = torch.empty(len(w))
    for i in range(len(w)):
        Ep = E - (E @ w[i]).unsqueeze(1) * w[i]
        scales[i] = torch.linalg.norm(Ep - Ep.mean(0), dim=1).mean()
    return scales[triples[:, 1]], float(scales.mean())


def relation_norms(model, state):
    if model == "TransH":
        W = state["relation_normal_translations.weight"]
    elif model == "MuRE":
        W = state["relation_translations.weight"]
    else:
        W = state["relation_embeddings.weight"]
    return torch.linalg.norm(W, dim=1).numpy()


# ------------------------------------------------------------- cyclic load
def incidence_matrix(graph_path):
    """The signed cycle-relation incidence matrix M of Theorem 3.1,
    M[C, r] = mu_C(r), over a fundamental cycle basis, plus the per-relation
    triple frequency (the confound that makes a raw norm-vs-load correlation
    uninterpretable: relations on many cycles are also relations used often)."""
    triples, G = [], nx.Graph()
    freq = defaultdict(int)
    with open(graph_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) != 3:
                continue
            triples.append(tuple(p)); freq[p[1]] += 1
            G.add_edge(p[0], p[2])
    orient = {}
    for h, r, t in triples:
        orient.setdefault(frozenset((h, t)), []).append((h, r, t))
    rels = sorted(freq)
    ridx = {r: i for i, r in enumerate(rels)}
    rows = []
    for cyc in nx.cycle_basis(G):
        v = np.zeros(len(rels)); k = len(cyc)
        for i in range(k):
            u, w = cyc[i], cyc[(i + 1) % k]
            for (h, r, t) in orient.get(frozenset((u, w)), []):
                v[ridx[r]] += 1 if (h, t) == (u, w) else -1
        if v.any():
            rows.append(v)
    M = np.array(rows) if rows else np.zeros((0, len(rels)))
    return M, rels, ridx, dict(freq)


def rowspace_energy(M, R_emb, tol=1e-8):
    """Fraction of relation-embedding energy lying in row(M).

    Theorem 3.1 read quantitatively: an epsilon-solution must keep the
    row(M) component of the relation matrix within O(epsilon) of the origin,
    while ker(M) is free.  For an isotropic R the expected fraction is
    kappa/|R|; a collapse-class model should sit far below it and an immune
    model at it.  This is the confound-free version of the norm-vs-load
    correlation: it asks *which directions* are suppressed, not whether big
    relations are also frequent ones.
    """
    if M.size == 0:
        return math.nan, 0, math.nan
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    kappa = int((s > tol * max(1.0, s[0])).sum())
    if kappa == 0:
        return math.nan, 0, math.nan
    P = Vt[:kappa]                      # orthonormal basis of row(M)
    total = float((R_emb ** 2).sum())
    inrow = float(((P @ R_emb) ** 2).sum())
    return inrow / total if total else math.nan, kappa, kappa / M.shape[1]


def slot_weighted_load(graph_path):
    """load(r) = sum over fundamental cycles of |mu_C(r)| / |l(C)|.

    mu_C(r) is the SIGNED multiplicity of r on C (Section 2.1): traversing the
    cycle in a fixed direction, +1 for each edge crossed in its stored
    orientation and -1 against it.  |l(C)| is the number of distinct relation
    slots the cycle offers -- the dilution denominator of Theorem 3.4.
    """
    triples, G = [], nx.Graph()
    with open(graph_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) != 3:
                continue
            triples.append(tuple(p))
            G.add_edge(p[0], p[2])
    # stored orientation of each undirected edge (first one wins on parallels)
    orient = {}
    for h, r, t in triples:
        orient.setdefault(frozenset((h, t)), []).append((h, r, t))

    load = defaultdict(float)
    n_cycles = 0
    for cyc in nx.cycle_basis(G):
        seen, k = defaultdict(int), len(cyc)
        for i in range(k):
            u, v = cyc[i], cyc[(i + 1) % k]
            for (h, r, t) in orient.get(frozenset((u, v)), []):
                seen[r] += 1 if (h, t) == (u, v) else -1
        slots = len([r for r in seen])
        if not slots:
            continue
        n_cycles += 1
        for r, mu in seen.items():
            load[r] += abs(mu) / slots
    return dict(load), n_cycles


# ------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="Experiments/paper")
    ap.add_argument("--cells", default="KGs/synthetic_planar")
    ap.add_argument("--out", default="paper_exp/10_closure_measurements")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tag", default="nr050_e300")
    args = ap.parse_args()

    runs, cells = ROOT / args.runs, ROOT / args.cells
    out = ROOT / args.out
    (out / "results").mkdir(parents=True, exist_ok=True)

    loads, incid = {}, {}
    for cell in CELLS:
        loads[cell] = slot_weighted_load(cells / cell / "full_graph.txt")
        incid[cell] = incidence_matrix(cells / cell / "full_graph.txt")
        M = incid[cell][0]
        print(f"{FAMILY_NAME[cell]:20s} cycles={loads[cell][1]:5d} "
              f"relations-on-cycles={len(loads[cell][0])} M={M.shape}")

    eps_rows, norm_rows, row_rows = [], [], []
    for cell in CELLS:
        load_r, _ = loads[cell]
        M, rels, ridx, freq = incid[cell]
        for model in TRANSPORT + UNTARGETED:
            for seed in range(args.seeds):
                run = runs / f"{cell}_{model}_seed{seed}_{args.tag}_real"
                if not (run / "model.pt").exists():
                    continue
                state = load_state(run)
                r2i = idx_map(run / "relation_to_idx.csv")

                # (A) residual epsilon -- transport geometries only
                if model in TRANSPORT:
                    tri = torch.from_numpy(np.load(run / "train_set.npy")).long()
                    res = transport_residuals(model, state, tri).numpy()
                    # Theorem 3.6's condition, evaluated per training triple:
                    # the query's own entity outranks the true tail exactly when
                    # ||r|| < ||eps_e||.  This is the theorem's prediction of the
                    # self-candidate rate, measured rather than inferred.
                    self_sc = transport_residuals(model, state, tri,
                                                  self_candidate=True).numpy()
                    rn = relation_norms(model, state)[tri[:, 1].numpy()]
                    per_triple_scale, scale = entity_scale(model, state, tri)
                    per_triple_scale = per_triple_scale.numpy()
                    eps_rows.append(dict(
                        family=FAMILY_NAME[cell], model=model, cls=CLASS[model],
                        seed=seed, n_triples=int(len(res)),
                        eps_max=float(res.max()), eps_p99=float(np.percentile(res, 99)),
                        eps_p95=float(np.percentile(res, 95)),
                        eps_mean=float(res.mean()), eps_median=float(np.median(res)),
                        entity_scale=scale,
                        eps_median_rel=float(np.median(res / per_triple_scale)),
                        median_rel_norm=float(np.median(relation_norms(model, state))),
                        selfscore_median=float(np.median(self_sc)),
                        # Theorem 3.6 as stated (additive transports only)
                        selfcand_additive=float((rn < res).mean()),
                        # the same condition in the geometry's own transport,
                        # valid for every point-targeted score
                        selfcand_predicted=float((self_sc < res).mean())))

                # (B) relation norm vs slot-weighted cyclic load
                nrm = relation_norms(model, state)
                scale = float(np.mean(nrm)) or 1.0
                for rel, i in r2i.items():
                    norm_rows.append(dict(
                        family=FAMILY_NAME[cell], model=model, cls=CLASS[model],
                        seed=seed, relation=rel, load=float(load_r.get(rel, 0.0)),
                        freq=int(freq.get(rel, 0)),
                        norm=float(nrm[i]), norm_rel=float(nrm[i] / scale)))

                # (C) row-space energy: which directions are suppressed
                W = (state["relation_normal_translations.weight"] if model == "TransH"
                     else state["relation_translations.weight"] if model == "MuRE"
                     else state["relation_embeddings.weight"]).numpy()
                # align the embedding rows with M's relation ordering
                keep = [(ridx[r], r2i[r]) for r in rels if r in r2i]
                A = np.zeros((len(rels), W.shape[1]))
                for mi, ei in keep:
                    A[mi] = W[ei]
                frac, kappa, expect = rowspace_energy(M, A)
                row_rows.append(dict(
                    family=FAMILY_NAME[cell], model=model, cls=CLASS[model],
                    seed=seed, n_rel=len(rels), kappa=kappa,
                    rowspace_energy=frac, isotropic_expectation=expect,
                    suppression=(frac / expect) if expect else math.nan))
                print(f"  {FAMILY_NAME[cell]:20s} {model:9s} s{seed} ok")

    import csv
    with open(out / "results" / "residual_epsilon.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eps_rows[0]))
        w.writeheader(); w.writerows(eps_rows)
    with open(out / "results" / "relation_norm_load.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(norm_rows[0]))
        w.writeheader(); w.writerows(norm_rows)

    with open(out / "results" / "rowspace_energy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row_rows[0]))
        w.writeheader(); w.writerows(row_rows)

    # per (family, model) rank correlation of load against norm, with the
    # frequency confound partialled out (Spearman on ranks, residualised)
    def partial(x, y, z):
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        rz = np.argsort(np.argsort(z)).astype(float)
        def resid(a):
            A = np.c_[np.ones_like(rz), rz]
            return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
        ex, ey = resid(rx), resid(ry)
        if ex.std() < 1e-12 or ey.std() < 1e-12:
            return math.nan
        return float(np.corrcoef(ex, ey)[0, 1])

    corr = []
    by = defaultdict(list)
    for r in norm_rows:
        by[(r["family"], r["model"])].append((r["load"], r["norm_rel"], r["freq"]))
    for (fam, model), xs in sorted(by.items()):
        a = np.array([x[0] for x in xs]); b = np.array([x[1] for x in xs])
        c = np.array([x[2] for x in xs], dtype=float)
        on = a > 0
        rho, p = spearmanr(a, b)
        rho_on, p_on = (spearmanr(a[on], b[on]) if on.sum() > 3 else (math.nan, math.nan))
        corr.append(dict(family=fam, model=model, cls=CLASS[model], n=len(xs),
                         n_on_cycles=int(on.sum()), rho_all=float(rho), p_all=float(p),
                         rho_on_cycles=float(rho_on), p_on_cycles=float(p_on),
                         rho_partial_freq=partial(a, b, c),
                         rho_freq_norm=float(spearmanr(c, b)[0])))
    with open(out / "results" / "norm_load_correlation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(corr[0]))
        w.writeheader(); w.writerows(corr)
    print(f"\nwrote {out}/results/{{residual_epsilon,relation_norm_load,"
          f"norm_load_correlation}}.csv")


if __name__ == "__main__":
    main()
