#!/usr/bin/env python3
"""realkg_analysis.py -- measuring the closure-relevant geometry of
real-world KGs directly (not reduced to planar subsamples), and joining
that geometry against where trained models actually fail on held-out
test triples.

  geometry  the native geometric audit: skeleton stats (n, m, beta, R),
            T5 exposure (symmetric-pair fraction) per relation, and
            (--cycle-basis) a fundamental cycle basis with per-relation
            slot-weighted load L_2(r) -- the same quantities Table 1
            reports for the synthetic cells. Writes
            <dataset>/geometry_audit.json.
  failures  the training-pass analysis: WHERE do models fail on a real
            KG's held-out test set, and does the closure theory explain
            it? Joins per-triple filtered test ranks, the geometry audit's
            per-relation L_2/symmetric fraction, and the Thm 3 mechanism
            probe (is the top-ranked wrong tail candidate the query's own
            head?). Writes <dataset>/failure_analysis_<tag>.json.

Usage:
    .venv/bin/python src/evaluation/realkg_analysis.py geometry KGs/WN18RR --cycle-basis
    .venv/bin/python src/evaluation/realkg_analysis.py failures \
        --dataset KGs/WN18RR --tag wn18rr
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import networkx as nx  # noqa: E402

from evaluation.evaluator import Evaluator, _index, _read_triples  # noqa: E402

try:
    from scipy.stats import spearmanr
except ImportError:  # degrade gracefully
    spearmanr = None


def read_triples(path):
    out = []
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3:
                out.append(tuple(parts))
    return out


class RealKGAnalysis:
    def add_arguments(self, ap):
        pass

    def run(self, args):
        raise NotImplementedError


class Geometry(RealKGAnalysis):
    """the native geometric audit (roadmap R11): skeleton stats, T5
    exposure per relation, and (--cycle-basis) a fundamental cycle basis
    with per-relation slot-weighted load L_2(r) = sum_C m_C(r)/|l(C)|^2.
    Cycle statistics are basis-dependent (fundamental basis off a BFS
    spanning tree): absolute L_2 values are comparable within one audit;
    orderings (which relations carry the load) are the robust reading.
    """

    def add_arguments(self, ap):
        ap.add_argument("dataset_dir", help="dir with train.txt (tab-separated h r t)")
        ap.add_argument("--split", default="train.txt")
        ap.add_argument("--cycle-basis", action="store_true",
                         help="compute the fundamental-cycle-basis L_2 audit "
                              "(minutes on WN18RR-sized graphs)")
        ap.add_argument("--top", type=int, default=15,
                         help="how many top-loaded relations to print")

    def run(self, args):
        ds = Path(args.dataset_dir)
        if not ds.is_absolute() and not ds.exists():
            ds = ROOT / args.dataset_dir
        triples = read_triples(ds / args.split)
        report = {"dataset": str(ds), "split": args.split, "n_triples": len(triples)}

        rel_count = Counter(r for _, r, _ in triples)
        R = len(rel_count)
        triple_set = set(triples)
        sym_frac, self_loops = {}, Counter()
        for r in rel_count:
            rt = [(h, t) for h, rr, t in triples if rr == r]
            n_sym = sum(1 for h, t in rt if (t, r, h) in triple_set and h != t)
            sym_frac[r] = n_sym / len(rt)
            self_loops[r] = sum(1 for h, t in rt if h == t)

        G = nx.Graph()
        pair_rels = defaultdict(set)          # skeleton edge -> relations on it
        for h, r, t in triples:
            if h == t:
                continue
            key = (h, t) if h <= t else (t, h)
            pair_rels[key].add(r)
            G.add_edge(*key)
        n, m = G.number_of_nodes(), G.number_of_edges()
        comps = list(nx.connected_components(G))
        c = len(comps)
        beta = m - n + c
        report.update({
            "n_entities": n, "m_skeleton": m, "components": c,
            "beta": beta, "R": R, "beta_over_R": beta / R,
            "multi_edge_pairs": sum(1 for k in pair_rels if len(pair_rels[k]) > 1),
            "self_loop_triples": sum(self_loops.values()),
        })
        print(f"{ds.name} [{args.split}]  triples={len(triples)}  n={n}  "
              f"m_skel={m}  c={c}  beta={beta}  R={R}  beta/R={beta / R:.1f}")

        top_sym = sorted(sym_frac.items(), key=lambda kv: -kv[1])[:args.top]
        print(f"\nT5 exposure (symmetric-pair fraction, top {args.top}):")
        for r, f in top_sym:
            print(f"  {f:6.3f}  {r}  ({rel_count[r]} triples, "
                  f"{self_loops[r]} self-loops)")
        report["symmetric_pair_fraction"] = dict(sorted(sym_frac.items()))
        report["relation_triple_counts"] = dict(rel_count)

        if args.cycle_basis:
            giant = max(comps, key=len)
            H = G.subgraph(giant)
            print(f"\ncycle basis on the giant component "
                  f"({len(giant)} nodes, {H.number_of_edges()} edges)...")
            basis = nx.cycle_basis(H)
            L2 = defaultdict(float)
            part = defaultdict(int)
            mono = 0
            lens, slots = [], []
            for cyc in basis:
                k = len(cyc)
                m_C = Counter()
                for i in range(k):
                    u, v = cyc[i], cyc[(i + 1) % k]
                    key = (u, v) if u <= v else (v, u)
                    for r in pair_rels[key]:
                        m_C[r] += 1
                s = len(m_C)
                lens.append(k)
                slots.append(s)
                if s == 1:
                    mono += 1
                for r, mc in m_C.items():
                    L2[r] += mc / (s * s)
                    part[r] += 1
            lens.sort()
            slots.sort()
            report["cycle_basis"] = {
                "n_cycles": len(basis),
                "mono_cycles": mono,
                "cycle_len_mean": sum(lens) / len(lens),
                "cycle_len_median": lens[len(lens) // 2],
                "slots_mean": sum(slots) / len(slots),
                "slots_median": slots[len(slots) // 2],
                "L2": dict(sorted(L2.items())),
                "cycle_participation": dict(sorted(part.items())),
            }
            print(f"  {len(basis)} basis cycles, {mono} monochromatic "
                  f"({mono / len(basis):.1%}); len mean/med "
                  f"{report['cycle_basis']['cycle_len_mean']:.1f}/"
                  f"{report['cycle_basis']['cycle_len_median']}; slots mean/med "
                  f"{report['cycle_basis']['slots_mean']:.1f}/"
                  f"{report['cycle_basis']['slots_median']}")
            print(f"\n  per-relation L_2 (top {args.top}):")
            for r, v in sorted(L2.items(), key=lambda kv: -kv[1])[:args.top]:
                print(f"    L2={v:10.1f}  cycles={part[r]:7d}  "
                      f"sym={sym_frac.get(r, 0):.2f}  {r}  "
                      f"({rel_count[r]} triples)")

        out = ds / "geometry_audit.json"
        with open(out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nwrote {out}")


class Failures(RealKGAnalysis):
    """R11's training-pass analysis: WHERE do models fail on a real KG's
    held-out test set, and does the closure theory explain it? Joins
    per-triple filtered test ranks, the geometry audit's per-relation
    L_2/symmetric fraction, and the Thm 3 mechanism probe. Checks four
    pre-registered predictions: P1 (L_2 vs ComplEx-TransE deficit,
    non-symmetric relations), P2 (symmetric relations crater for
    TransE/TransH), P4 (H@10-H@1 spread co-locates with load); P3 (the
    reflexive slot) needs a held-out self_only-sampled run, not computed
    here.
    """

    def add_arguments(self, ap):
        ap.add_argument("--dataset", required=True)
        ap.add_argument("--tag", required=True,
                         help="<run-root>/realkg_<tag>_<Model>_gen run dirs")
        ap.add_argument("--run-root", default="Experiments",
                         help="where the run dirs live, relative to the repo "
                              "root (default: Experiments). Point this at a "
                              "staging dir to score checkpoints imported from "
                              "another machine without overwriting local runs.")
        ap.add_argument("--out-tag", default=None,
                         help="suffix for <dataset>/failure_analysis_<out-tag>"
                              ".json (default: --tag)")
        ap.add_argument("--models", default="TransE,TransH,DistMult,ComplEx,RotatE,MuRE")
        ap.add_argument("--min-test", type=int, default=5,
                         help="skip relations with fewer test triples than this")

    @staticmethod
    def tail_ranks_and_self(ev, test_idx, er_vocab):
        """Tail-direction filtered ranks + whether the top wrong candidate
        is the query's own head, per triple."""
        device = next(ev.model.parameters()).device
        n = len(test_idx)
        heads = torch.as_tensor(test_idx[:, 0], dtype=torch.long)
        rels = torch.as_tensor(test_idx[:, 1], dtype=torch.long)
        tails = torch.as_tensor(test_idx[:, 2], dtype=torch.long)
        ranks, self_top = [], []
        with torch.no_grad():
            for b0 in range(0, n, 128):
                b1 = min(b0 + 128, n)
                h, r, t = (heads[b0:b1].to(device), rels[b0:b1].to(device),
                           tails[b0:b1].to(device))
                hr = torch.stack((h, r), dim=1)
                scores = ev.model.forward_k_vs_all(hr).clone()
                tgt = scores.gather(1, t.view(-1, 1)).squeeze(1)
                for j in range(b1 - b0):
                    key = (int(h[j]), int(r[j]))
                    tg = int(t[j])
                    for cand in er_vocab.get(key, ()):
                        if cand != tg:
                            scores[j, cand] = float("-inf")
                scores.scatter_(1, t.view(-1, 1), tgt.view(-1, 1))
                rk = (scores > tgt.unsqueeze(1)).sum(dim=1) + 1
                s2 = scores.clone()
                s2.scatter_(1, t.view(-1, 1),
                            torch.full_like(tgt.view(-1, 1), float("-inf")))
                tw = s2.argmax(dim=1)
                ranks += rk.tolist()
                self_top += (tw == h).tolist()
        return ranks, self_top

    def run(self, args):
        from evaluation.evaluator import _vocab

        ds = Path(args.dataset)
        if not ds.exists():
            ds = ROOT.parent / args.dataset
        audit = json.load(open(ds / "geometry_audit.json"))
        L2 = audit.get("cycle_basis", {}).get("L2", {})
        sym = audit["symmetric_pair_fraction"]
        tri_count = audit["relation_triple_counts"]
        test_triples = _read_triples(str(ds / "test.txt"))
        graph_path = str(ds / "full_graph.txt")

        per_model = {}
        for model in args.models.split(","):
            run_dir = ROOT / args.run_root / f"realkg_{args.tag}_{model}_gen"
            if not (run_dir / "model.pt").exists():
                print(f"SKIP {model}: no checkpoint at {run_dir}")
                continue
            ev = Evaluator(str(run_dir))
            full_idx = _index(_read_triples(graph_path), ev.entity_to_idx, ev.relation_to_idx)
            er = _vocab(full_idx, (0, 1), 2)
            test_idx = _index(test_triples, ev.entity_to_idx, ev.relation_to_idx)
            ranks, self_top = self.tail_ranks_and_self(ev, test_idx, er)
            per_model[model] = (ranks, self_top)
            fails = [i for i, r in enumerate(ranks) if r > 1]
            st_all = sum(self_top) / len(self_top)
            st_fail = (sum(self_top[i] for i in fails) / len(fails)) if fails else 0.0
            mrr = sum(1.0 / r for r in ranks) / len(ranks)
            print(f"{model:9s} test tail-MRR {mrr:.4f}  "
                  f"P(top-wrong=self) all {st_all:.3f} | among failures {st_fail:.3f}")

        if not per_model:
            return

        rel_of = [r for _, r, _ in test_triples]
        rows = {}
        for rel in sorted(set(rel_of)):
            ix = [i for i, r in enumerate(rel_of) if r == rel]
            if len(ix) < args.min_test:
                continue
            row = {"n_test": len(ix), "sym": sym.get(rel, 0.0),
                   "L2_per_triple": (L2.get(rel, 0.0) / tri_count.get(rel, 1))
                   if tri_count.get(rel) else 0.0}
            for model, (ranks, _) in per_model.items():
                rr = [ranks[i] for i in ix]
                row[f"{model}_mrr"] = sum(1.0 / r for r in rr) / len(rr)
                row[f"{model}_h1"] = sum(r == 1 for r in rr) / len(rr)
                row[f"{model}_h10"] = sum(r <= 10 for r in rr) / len(rr)
            rows[rel] = row

        print(f"\nper-relation (test tail direction, n>={args.min_test}), "
              f"sorted by L2/triple:")
        hdr_models = [m for m in per_model]
        print("  L2/tri  sym  n_test  " + "  ".join(f"{m:>8s}" for m in hdr_models)
              + "  relation")
        for rel, row in sorted(rows.items(), key=lambda kv: -kv[1]["L2_per_triple"]):
            print(f"  {row['L2_per_triple']:6.2f} {row['sym']:4.2f} "
                  f"{row['n_test']:6d}  "
                  + "  ".join(f"{row[f'{m}_mrr']:8.3f}" for m in hdr_models)
                  + f"  {rel}")

        if "TransE" in per_model and "ComplEx" in per_model:
            nonsym = [(row["L2_per_triple"], row["ComplEx_mrr"] - row["TransE_mrr"])
                      for row in rows.values() if row["sym"] < 0.5]
            symr = [(rel, row) for rel, row in rows.items() if row["sym"] >= 0.5]
            if spearmanr and len(nonsym) >= 4:
                rho, p = spearmanr([a for a, _ in nonsym], [b for _, b in nonsym])
                print(f"\nP1  Spearman(L2/triple, ComplEx-TransE deficit), "
                      f"non-symmetric relations (n={len(nonsym)}): "
                      f"rho={rho:.3f} p={p:.3g}")
            if symr:
                print("P2  symmetric relations (sym>=0.5):")
                for rel, row in symr:
                    cols = "  ".join(f"{m}={row[f'{m}_mrr']:.3f}" for m in hdr_models)
                    print(f"    {rel}: {cols}")
            spread = [(row["L2_per_triple"], row["TransE_h10"] - row["TransE_h1"])
                      for row in rows.values() if row["sym"] < 0.5]
            if spearmanr and len(spread) >= 4:
                rho, p = spearmanr([a for a, _ in spread], [b for _, b in spread])
                print(f"P4  Spearman(L2/triple, TransE H@10-H@1 spread), "
                      f"non-symmetric (n={len(spread)}): rho={rho:.3f} p={p:.3g}")

        out = ds / f"failure_analysis_{args.out_tag or args.tag}.json"
        with open(out, "w") as f:
            json.dump({"rows": rows,
                       "self_top": {m: {"all": sum(s) / len(s), "n": len(s)}
                                    for m, (_, s) in per_model.items()}}, f, indent=2)
        print(f"\nwrote {out}")


ANALYSES = {
    "geometry": Geometry,
    "failures": Failures,
}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="analysis", required=True)
    instances = {}
    for name, cls in ANALYSES.items():
        inst = cls()
        instances[name] = inst
        doc = (cls.__doc__ or "").strip().splitlines()
        p = sub.add_parser(name, help=doc[0] if doc else "")
        inst.add_arguments(p)
    args = ap.parse_args()
    instances[args.analysis].run(args)


if __name__ == "__main__":
    main()
