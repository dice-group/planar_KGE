#!/usr/bin/env python3
"""build_story_tables.py -- three summary tables from what is on disk:

  Table 1  instrument card: one row per cell, structural/labeling features
           computed from the emitted triples alone (no model involved).
  Table 2  realization evaluations: filtered Train MRR (headline +
           background-role slice) per model, straight from eval_report.json.
           Plus the girth-dial dimension block.
  Table 3  the alpha ladder: per-relation background MRR (TransE) pooled
           over the designed suites, Spearman-correlated against each
           candidate dose -- beta/R, unweighted cycle participation, and
           L_alpha(r) = sum_C m_C(r)/|l(C)|^alpha for a sweep of alpha --
           so the exponent is chosen by the data, in front of the reader.

Cycle statistics use the same fundamental-cycle-basis methodology as
evaluation.evaluator.closure_diagnostics (nx.cycle_basis on the entity
skeleton, edge -> relation-set map); they are basis-dependent and are only
compared within matched designs.

Writes docs/story_tables.md. Table 3 loads every fit cell's trained TransE
checkpoint to rank all its background triples (GPU recommended); skip with
--skip-fit for a quick Table 1/2 regen.

Usage:
    .venv/bin/python build_story_tables.py [--skip-fit]
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx
from scipy.stats import spearmanr

from evaluation import ExpDir

ROOT = Path(__file__).resolve().parents[2]
KGS = ROOT / "KGs" / "synthetic_planar"
EXP = ExpDir(ROOT / "Experiments")

LOAD_TAGS = ("outer", "apol", "serpar", "grid", "bipart", "hubstar", "triflip")
MODELS = ("TransE", "DistMult", "ComplEx", "RotatE", "TransH", "MuRE")
ALPHAS = (0.5, 1.0, 1.5, 2.0, 3.0)
# suites whose (cell, relation) points enter the alpha-ladder fit: the three
# designed dials plus three full load sweeps (one short-cycle, one
# long-chord, one lattice)
FIT_SUITES = ("girth", "mono", "load_apol", "load_outer", "load_grid")


def discover_cells():
    """(suite, cell, dataset_dir, run_prefix) for every primary-seed cell;
    run dir for a model is EXP / f'{run_prefix}_{model}_real'."""
    cells = []
    for tag in LOAD_TAGS:
        base = KGS / f"load_sweep_{tag}"
        for d in sorted(base.glob("nbg*")):
            if "_s" in d.name:          # label-seed replicas: excluded here
                continue
            cells.append((f"load_{tag}", d.name, d, f"load_sweep_{tag}_{d.name}"))
    for d in sorted((KGS / "girth_dial").glob("*_k*")):
        cells.append(("girth", d.name, d, f"girth_{d.name}"))
    seen_mono = set()
    for d in sorted((KGS / "mono_dial").glob("*_f*")):
        realized = json.load(open(d / "manifest.json"))["realized"]
        key = (d.name.split("_")[0], realized.get("n_mono_cycles", 0))
        if key in seen_mono:            # saturated duplicates: byte-identical
            continue
        seen_mono.add(key)
        cells.append(("mono", d.name, d, f"mono_{d.name}"))
    for d in sorted((KGS / "parity_dial").glob("*_c*")):
        cells.append(("parity", d.name, d, f"parity_{d.name}"))
    return cells


def cycle_features(graph_path, basis="fundamental"):
    """Cell-level cycle statistics + per-relation load candidates, from the
    triples alone (closure_diagnostics' methodology, alpha generalized).

    `basis` selects the cycle basis these are measured on. "fundamental" is
    nx.cycle_basis, kept as the default so existing story tables stay
    comparable with what is already on disk; "near-minimal" is the
    basis-stable choice and is what reporting code should pass. The
    statistics below are strongly basis-dependent -- see
    evaluation/cycle_basis.py.
    """
    triples = [tuple(line.split("\t"))
               for line in open(graph_path).read().splitlines()]
    G = nx.Graph()
    edge_rels = defaultdict(set)
    for h, r, t in triples:
        if h == t:
            continue
        G.add_edge(h, t)
        edge_rels[frozenset((h, t))].add(r)

    lengths, slot_counts, n_odd, max_mono = [], [], 0, 0
    participation = defaultdict(int)
    load = {a: defaultdict(float) for a in ALPHAS}
    if basis == "near-minimal":
        from evaluation.cycle_basis import near_minimal_basis
        cycles = near_minimal_basis(G)
    else:
        cycles = nx.cycle_basis(G)
    for cyc in cycles:
        k = len(cyc)
        edges = [frozenset((cyc[i], cyc[(i + 1) % k])) for i in range(k)]
        m_c = defaultdict(int)
        for e in edges:
            for r in edge_rels[e]:
                m_c[r] += 1
        slots = max(1, len(m_c))
        lengths.append(k)
        slot_counts.append(slots)
        n_odd += k % 2
        max_mono = max(max_mono, max(m_c.values()))
        for r, m in m_c.items():
            participation[r] += m
            for a in ALPHAS:
                load[a][r] += m / slots ** a

    stats = {
        "n_triples": len(triples),
        "cyc_len_mean": statistics.mean(lengths) if lengths else 0.0,
        "cyc_len_med": statistics.median(lengths) if lengths else 0,
        "slots_mean": statistics.mean(slot_counts) if slot_counts else 0.0,
        "odd_frac": n_odd / len(lengths) if lengths else 0.0,
        "max_mono": max_mono,
    }
    return stats, participation, load


def read_report(run_prefix, model):
    path = EXP / f"{run_prefix}_{model}_real" / "eval_report.json"
    if not path.exists():
        return None
    report = json.load(open(path))
    return {"mrr": report["MRR"],
            "bg": report["by_role"].get("background", {}).get("MRR")}


def fmt(x, spec=".3f"):
    return format(x, spec) if x is not None else "--"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fit", action="store_true",
                    help="skip Table 3 (needs GPU checkpoint evals)")
    args = ap.parse_args()

    cells = discover_cells()
    out = ["# Story tables (generated by build_story_tables.py -- do not edit)",
           ""]

    # ---------------- Table 1: instrument card
    out += ["## Table 1 -- instrument card (from triples alone)", "",
            "| suite | cell | n | m | beta | R_used | beta/R | triples "
            "| len_mean | len_med | slots_mean | odd_frac | max_mono "
            "| rho_inv | rho_card | delta_viol |",
            "|" + "---|" * 16]
    features = {}
    for suite, cell, d, run_prefix in cells:
        man = json.load(open(d / "manifest.json"))
        topo, realized = man["topology"], man["realized"]
        stats, part, load = cycle_features(d / "full_graph.txt")
        features[(suite, cell)] = (part, load, topo, realized)
        r_used = realized["R_used"]
        out.append(
            f"| {suite} | {cell} | {topo['n']} | {topo['m']} | {topo['beta']} "
            f"| {r_used} | {topo['beta'] / r_used:.2f} | {stats['n_triples']} "
            f"| {stats['cyc_len_mean']:.2f} | {stats['cyc_len_med']} "
            f"| {stats['slots_mean']:.2f} | {stats['odd_frac']:.3f} "
            f"| {stats['max_mono']} | {realized['rho_inv']:.3f} "
            f"| {realized['rho_card']:.3f} "
            f"| {man['violations'].get('delta_unavoidable', 0)} |")
    out.append("")

    # ---------------- Table 2: realization evaluations
    out += ["## Table 2 -- realization evaluations (filtered Train MRR, "
            "headline / background slice)", "",
            "| suite | cell | " + " | ".join(f"{m} | {m} bg" for m in MODELS) + " |",
            "|" + "---|" * (2 + 2 * len(MODELS))]
    for suite, cell, d, run_prefix in cells:
        row = [suite, cell]
        for model in MODELS:
            r = read_report(run_prefix, model)
            row += [fmt(r and r["mrr"]), fmt(r and r["bg"])]
        out.append("| " + " | ".join(row) + " |")
    out.append("")

    # dimension block (girth apol cells; d=32 is round 1's unsuffixed run)
    out += ["### Table 2b -- dimension block (girth dial, apol, "
            "beta/R = 62.3 at every cell)", "",
            "| model | k | d=16 | d=32 | d=64 | d=128 | d=256 |",
            "|" + "---|" * 7]
    for model in ("TransE", "ComplEx"):
        for k in (0, 1, 3):
            row = [model, str(k)]
            for dim in (16, 32, 64, 128, 256):
                prefix = (f"girth_apol_k{k}" if dim == 32
                          else f"girth_apol_k{k}")
                name = (f"girth_apol_k{k}_{model}_real" if dim == 32
                        else f"girth_apol_k{k}_{model}_d{dim}_real")
                path = EXP / name / "eval_report.json"
                row.append(fmt(json.load(open(path))["MRR"] if path.exists() else None))
            out.append("| " + " | ".join(row) + " |")
    out.append("")

    # ---------------- Table 3: the alpha ladder
    if not args.skip_fit:
        from evaluation.evaluator import Evaluator

        # run-dir naming has drifted across suites since this was last
        # exercised: the short form below is what discover_cells()'s own
        # docstring promises, but the load-sweep suites' actual archived
        # runs (Experiments/nr50_e300/) carry an extra _nr050_e300_ infix.
        # Try both rather than picking one and silently losing the other.
        def _find_run_dir(run_prefix, model):
            for name in (f"{run_prefix}_{model}_real",
                         f"{run_prefix}_{model}_nr050_e300_real"):
                run_dir = EXP / name
                if (run_dir / "eval_report.json").exists():
                    return run_dir
            return None

        points = []   # (suite, candidate values dict, mrr)
        for suite, cell, d, run_prefix in cells:
            if suite not in FIT_SUITES:
                continue
            run_dir = _find_run_dir(run_prefix, "TransE")
            if run_dir is None:
                continue
            part, load, topo, realized = features[(suite, cell)]
            graph_path = str(d / "full_graph.txt")
            triples = [tuple(line.split("\t"))
                       for line in open(graph_path).read().splitlines()]
            bg = [t for t in triples if t[1].startswith("rB")]
            ev = Evaluator(str(run_dir))
            ranks = ev.per_triple_ranks(bg, graph_path)
            rr, cnt = defaultdict(float), defaultdict(int)
            for (h, r, t), rk in zip(bg, ranks):
                if rk is None:
                    continue
                rr[r] += (1 / rk[0] + 1 / rk[1]) / 2
                cnt[r] += 1
            beta_over_r = topo["beta"] / realized["R_used"]
            for r in rr:
                cand = {"beta/R (cell)": beta_over_r,
                        "P(r) unweighted": part.get(r, 0)}
                for a in ALPHAS:
                    cand[f"L_a, a={a}"] = load[a].get(r, 0.0)
                points.append((suite, cand, rr[r] / cnt[r]))
            print(f"[fit] {suite}/{cell}: {len(rr)} relations", flush=True)

        out += ["## Table 3 -- the alpha ladder "
                "(per-relation background MRR, TransE, pooled)", "",
                f"{len(points)} (cell, relation) points from suites: "
                + ", ".join(FIT_SUITES), "",
                "| candidate dose | pooled | " +
                " | ".join(FIT_SUITES) + " |",
                "|" + "---|" * (2 + len(FIT_SUITES))]
        cand_names = list(points[0][1]) if points else []
        for name in cand_names:
            cols = []
            for scope in ("pooled",) + FIT_SUITES:
                pts = [p for p in points if scope == "pooled" or p[0] == scope]
                if len(pts) < 5:
                    cols.append("--")
                    continue
                rho, p = spearmanr([p[1][name] for p in pts],
                                   [p[2] for p in pts])
                cols.append(f"{rho:+.3f}")
            out.append(f"| {name} | " + " | ".join(cols) + " |")
        out.append("")

    (ROOT / "docs" / "story_tables.md").write_text("\n".join(out) + "\n")
    print(f"wrote docs/story_tables.md ({len(cells)} cells)")


if __name__ == "__main__":
    main()
