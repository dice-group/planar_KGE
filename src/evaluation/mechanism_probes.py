#!/usr/bin/env python3
"""mechanism_probes.py -- microscope-level diagnostics that join per-triple
or per-edge structural quantities against a trained checkpoint's own
ranks, rather than reading an eval_report.json's aggregate MRR. Each class
below computes something an aggregate table can't show: where in the
graph's cycle structure a rank comes from, whether an instance's placement
(on- vs off-cycle) predicts its rank, or the identity/distribution of the
candidates a model loses to.

Consolidated from 3 formerly-standalone analyze_*.py scripts:
edge_cycle_vs_rank, pattern_placement, self_candidate_ranks -- see git
history for the originals.

Usage:
    .venv/bin/python src/evaluation/mechanism_probes.py <analysis> [--help]

Analyses: edge-cycle-vs-rank, pattern-placement, self-candidate-ranks.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import networkx as nx
from scipy.stats import mannwhitneyu, spearmanr

from evaluation.evaluator import Evaluator, _index, _read_triples, _vocab  # noqa: E402
from evaluation import ExpDir  # noqa: E402

KGS = ROOT / "KGs" / "synthetic_planar"
EXP = ExpDir(ROOT / "Experiments")


class MechanismProbe:
    def add_arguments(self, ap):
        pass

    def run(self, args):
        raise NotImplementedError


class EdgeCycleVsRank(MechanismProbe):
    """item C of the mediation-chain plan (load -> rule-geometry corruption
    -> inference failure): does the bipart/grid puzzle (bipart stays easy
    in the inverse slice despite beta/R ~ grid's) trace to where the
    inverse instances land in each graph's cycle structure?

    For every 'inverse' pattern instance in a cell's pattern_registry.json,
    joins edge cycle-basis participation (how many fundamental cycles the
    instance's base edge sits on) against the filtered rank of the
    HELD-OUT test.txt triple for that instance, requiring zero new
    training.
    """

    DEFAULTS = {
        "bipart_dir": "KGs/synthetic_planar/bipart_n1000",
        "grid_dir": "KGs/synthetic_planar/grid_r32_c32",
        "bipart_transe": "Experiments/2026-07-16 14-11-58.245898",
        "bipart_complex": "Experiments/2026-07-16 14-11-58.245947",
        "grid_transe": "Experiments/2026-07-16 14-10-59.694251",
        "grid_complex": "Experiments/2026-07-16 14-10-59.694300",
    }

    def add_arguments(self, ap):
        for k, v in self.DEFAULTS.items():
            ap.add_argument(f"--{k.replace('_', '-')}", default=v)

    @staticmethod
    def load_triples(path):
        rows = []
        with open(path) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) == 3:
                    rows.append(tuple(parts))
        return rows

    @classmethod
    def edge_cycle_participation(cls, triples):
        """Per-undirected-edge fundamental-cycle-basis participation (same
        methodology as evaluator.py's closure_diagnostics, but keyed by
        edge instead of aggregated by relation)."""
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

    @classmethod
    def collect_instances(cls, cell_dir):
        full = cls.load_triples(os.path.join(cell_dir, "full_graph.txt"))
        test = cls.load_triples(os.path.join(cell_dir, "test.txt"))
        test_set = set(test)
        participation = cls.edge_cycle_participation(full)
        registry = json.load(open(os.path.join(cell_dir, "pattern_registry.json")))

        instances = []
        for inst in registry:
            if inst["pattern"] != "inverse":
                continue
            (h, r, t, tag1), (t2, r_inv, h2, tag2) = inst["triples"]
            assert tag1 == "base" and tag2 == "implied", inst
            edge = frozenset((h, t))
            base, implied = (h, r, t), (t2, r_inv, h2)
            held_out = base if base in test_set else (implied if implied in test_set else None)
            instances.append({
                "id": inst["id"], "base": base, "implied": implied,
                "held_out": held_out, "raw_cycles": participation.get(edge, 0),
            })
        return full, instances

    @staticmethod
    def mrr_of(rows):
        rr = [0.5 * (1.0 / rk[0] + 1.0 / rk[1]) for rk in rows if rk is not None]
        return sum(rr) / len(rr) if rr else float("nan")

    def run(self, args):
        cells = {"bipart": (args.bipart_dir, args.bipart_transe, args.bipart_complex),
                 "grid": (args.grid_dir, args.grid_transe, args.grid_complex)}

        pooled = {"TransE": {}, "ComplEx": {}}
        for topo, (cell_dir, transe_dir, complex_dir) in cells.items():
            full, instances = self.collect_instances(cell_dir)
            cyc = [i["raw_cycles"] for i in instances]
            print(f"{topo}: {len(instances)} inverse instances, mean raw_cycles={sum(cyc) / len(cyc):.2f}, "
                  f"{sum(1 for i in instances if i['held_out'])} held out in test.txt")

            for model, run_dir in (("TransE", transe_dir), ("ComplEx", complex_dir)):
                ev = Evaluator(run_dir)

                # (a) every instance's implied triple, filtered rank against
                # the whole graph -- most are in train (memorized), a
                # minority are the genuine held-out test triples.
                implied_ranks = ev.per_triple_ranks(
                    [i["implied"] for i in instances], os.path.join(cell_dir, "full_graph.txt"))

                # (b) only the instances the split actually held out -- the
                # genuine "test rank" reading, small-n by construction.
                held = [(i["raw_cycles"], i["held_out"]) for i in instances if i["held_out"]]
                held_ranks = ev.per_triple_ranks(
                    [h for _, h in held], os.path.join(cell_dir, "full_graph.txt"))
                held_rows = [(cyc, rk) for (cyc, _), rk in zip(held, held_ranks) if rk is not None]

                print(f"  [{model}] all-instances(implied) MRR={self.mrr_of(implied_ranks):.4f} "
                      f"n={len(instances)}  |  held-out-only MRR={self.mrr_of(held_ranks):.4f} n={len(held_rows)}")
                if held_rows:
                    for c, rk in held_rows:
                        rr = 0.5 * (1.0 / rk[0] + 1.0 / rk[1])
                        print(f"      held-out triple: cycle_participation={c:3d}  rr={rr:.4f} "
                              f"(tail_rank={rk[0]}, head_rank={rk[1]})")

                pooled[model][topo] = {
                    "all_cyc": cyc, "all_rows": implied_ranks,
                    "held_cyc": [c for c, _ in held_rows], "held_rows": [rk for _, rk in held_rows],
                }
            print()

        print("=== bipart vs grid, pooled ===\n")
        for model in ("TransE", "ComplEx"):
            b, g = pooled[model]["bipart"], pooled[model]["grid"]
            u, p = mannwhitneyu(b["all_cyc"], g["all_cyc"], alternative="two-sided")
            print(f"[{model}] cycle participation, bipart(mean={sum(b['all_cyc']) / len(b['all_cyc']):.2f}) "
                  f"vs grid(mean={sum(g['all_cyc']) / len(g['all_cyc']):.2f}): Mann-Whitney p={p:.4g}")
            b_mrr, g_mrr = self.mrr_of(b["held_rows"]), self.mrr_of(g["held_rows"])
            print(f"         held-out-test MRR: bipart={b_mrr:.4f} (n={len(b['held_rows'])}) "
                  f"vs grid={g_mrr:.4f} (n={len(g['held_rows'])})")
            print()


class PatternPlacement(MechanismProbe):
    """item B's readout: per-placement-group implied-triple rank within
    ONE trained model, using the "placement"/"cycle_participation" tags
    Labeler writes to pattern_registry.json when
    Knobs.inv_placement="stratified". Same model, same graph, same
    relation -- only the edge's structural position (on- vs off-cycle)
    varies. Realization protocol, so this reads representability of each
    specific instance, not a tiny held-out slice.
    """

    MODELS = ("TransE", "ComplEx")

    def add_arguments(self, ap):
        ap.add_argument("--tag", default="apol")

    def run(self, args):
        tag = args.tag
        cell_dir = KGS / f"pattern_placement_{tag}"

        registry = json.load(open(cell_dir / "pattern_registry.json"))
        inverse = [e for e in registry if e["pattern"] == "inverse" and "placement" in e]
        high_n = sum(1 for e in inverse if e["placement"] == "high")
        low_n = sum(1 for e in inverse if e["placement"] == "low")
        print(f"{len(inverse)} placement-tagged inverse instances "
              f"(high mean cyc={sum(e['cycle_participation'] for e in inverse if e['placement'] == 'high') / max(1, high_n):.2f}, "
              f"low mean cyc={sum(e['cycle_participation'] for e in inverse if e['placement'] == 'low') / max(1, low_n):.2f})\n")

        implied = [tuple(inst["triples"][1][:3]) for inst in inverse]
        placements = [inst["placement"] for inst in inverse]
        graph_path = cell_dir / "full_graph.txt"

        for model in self.MODELS:
            rdir = EXP / f"pattern_placement_{tag}_{model}_real"
            if not (rdir / "model.pt").exists():
                print(f"[{model}] not trained yet ({rdir})")
                continue
            ev = Evaluator(str(rdir))
            ranks = ev.per_triple_ranks(implied, str(graph_path))

            by_group = {"high": [], "low": []}
            for placement, rk in zip(placements, ranks):
                if rk is None:
                    continue
                rr = 0.5 * (1.0 / rk[0] + 1.0 / rk[1])
                by_group[placement].append(rr)

            def mrr(xs):
                return sum(xs) / len(xs) if xs else float("nan")

            print(f"[{model}]")
            print(f"  high-cycle group: n={len(by_group['high']):3d} MRR={mrr(by_group['high']):.4f}")
            print(f"  low-cycle group:  n={len(by_group['low']):3d} MRR={mrr(by_group['low']):.4f}")
            if by_group["high"] and by_group["low"]:
                u, p = mannwhitneyu(by_group["high"], by_group["low"], alternative="two-sided")
                print(f"  Mann-Whitney U (high vs low RR): p={p:.4g}")
                if p < 0.05 and mrr(by_group["high"]) < mrr(by_group["low"]):
                    print("  -> CONFIRMS: on-cycle placement significantly lowers implied-triple rank")
                elif p < 0.05:
                    print("  -> significant but WRONG direction")
                else:
                    print("  -> not significant")
            print()


class SelfCandidateRanks(MechanismProbe):
    """second-level check of Thm 3 (the self-candidate ranking bound) on
    already-trained checkpoints; no new training. Computes, tail-
    direction, filtered exactly as Evaluator.score(): the true tail's
    filtered-rank distribution, P(top-ranked wrong candidate == query's
    own head), and P(beaten by self | beaten) -- the theorem's signature
    number.
    """

    PAIRS = [
        ("hardneg_tree_TransE_uniform_nr010_real",     "tree_n1000",          "tree TransE (beta=0 control)"),
        ("hardneg_tree_ComplEx_uniform_nr010_real",    "tree_n1000",          "tree ComplEx"),
        ("hardneg_apol_TransE_uniform_nr010_real",     "apol_n1000",          "apol TransE uniform"),
        ("hardneg_apol_ComplEx_uniform_nr010_real",    "apol_n1000",          "apol ComplEx uniform"),
        ("hardneg_grid_TransE_uniform_nr010_real",     "grid_r32_c32",        "grid TransE uniform"),
        ("hardneg_triflip_TransE_uniform_nr010_real",  "triflip_n1000_fpe10", "triflip TransE uniform"),
        ("hardneg_apol_k0_TransE_uniform_nr010_real",  "girth_dial/apol_k0",  "apol_k0 TransE uniform"),
        ("hardneg_apol_k0_TransE_self_only_nr010_real", "girth_dial/apol_k0", "apol_k0 TransE self_only"),
        ("hardneg_apol_k0_ComplEx_uniform_nr010_real", "girth_dial/apol_k0",  "apol_k0 ComplEx uniform"),
        # pending.md item 7: HubStar high-load cells at the base config
        # (nr=50/e=300) -- ComplEx's self-candidate rate should stay near
        # zero while TransE's stays high, same audit as the apol/triflip
        # rows above, applied to the coincidence-isolating family.
        ("load_sweep_hubstar_nbg0003_TransE_nr050_e300_real",  "load_sweep_hubstar/nbg0003", "hubstar nbg0003 (severest) TransE"),
        ("load_sweep_hubstar_nbg0003_ComplEx_nr050_e300_real", "load_sweep_hubstar/nbg0003", "hubstar nbg0003 (severest) ComplEx"),
        ("load_sweep_hubstar_nbg0005_TransE_nr050_e300_real",  "load_sweep_hubstar/nbg0005", "hubstar nbg0005 TransE"),
        ("load_sweep_hubstar_nbg0005_ComplEx_nr050_e300_real", "load_sweep_hubstar/nbg0005", "hubstar nbg0005 ComplEx"),
        ("load_sweep_hubstar_nbg0008_TransE_nr050_e300_real",  "load_sweep_hubstar/nbg0008", "hubstar nbg0008 TransE"),
        ("load_sweep_hubstar_nbg0008_ComplEx_nr050_e300_real", "load_sweep_hubstar/nbg0008", "hubstar nbg0008 ComplEx"),
    ]

    @staticmethod
    def analyze(run_dir: str, graph_path: str) -> dict:
        ev = Evaluator(run_dir)
        idx = _index(_read_triples(graph_path), ev.entity_to_idx, ev.relation_to_idx)
        er = _vocab(idx, (0, 1), 2)  # (h, r) -> known tails
        device = next(ev.model.parameters()).device
        heads = torch.as_tensor(idx[:, 0], dtype=torch.long)
        rels = torch.as_tensor(idx[:, 1], dtype=torch.long)
        tails = torch.as_tensor(idx[:, 2], dtype=torch.long)

        n = len(idx)
        rank_counts = {1: 0, 2: 0, "3-10": 0, ">10": 0}
        beaten = beaten_by_self = self_is_top_wrong = 0
        mrr_std_sum = h1_std_sum = mrr_ex_sum = h1_ex_sum = 0.0
        with torch.no_grad():
            for b0 in range(0, n, 256):
                b1 = min(b0 + 256, n)
                h, r, t = (heads[b0:b1].to(device), rels[b0:b1].to(device),
                           tails[b0:b1].to(device))
                hr = torch.stack((h, r), dim=1)
                scores = ev.model.forward_k_vs_all(hr).clone()
                tgt_score = scores.gather(1, t.view(-1, 1)).squeeze(1)
                for j in range(b1 - b0):
                    key = (int(h[j]), int(r[j]))
                    tgt = int(t[j])
                    for cand in er.get(key, ()):
                        if cand != tgt:
                            scores[j, cand] = float("-inf")
                scores.scatter_(1, t.view(-1, 1), tgt_score.view(-1, 1))
                ranks = (scores > tgt_score.unsqueeze(1)).sum(dim=1) + 1
                top = scores.argmax(dim=1)
                s2 = scores.clone()
                s2.scatter_(1, t.view(-1, 1),
                            torch.full_like(tgt_score.view(-1, 1), float("-inf")))
                top_wrong = s2.argmax(dim=1)
                # sensitivity row: rank with the self candidate ALSO masked
                # (nonstandard eval; quantifies how much of the deficit is
                # the self candidate sitting in the eval list vs broader
                # collapse)
                s3 = scores.clone()
                for j in range(b1 - b0):
                    if int(h[j]) != int(t[j]):
                        s3[j, int(h[j])] = float("-inf")
                ranks_ex = (s3 > tgt_score.unsqueeze(1)).sum(dim=1) + 1
                mrr_std_sum += (1.0 / ranks.float()).sum().item()
                h1_std_sum += (ranks == 1).sum().item()
                mrr_ex_sum += (1.0 / ranks_ex.float()).sum().item()
                h1_ex_sum += (ranks_ex == 1).sum().item()
                for j in range(b1 - b0):
                    rk = int(ranks[j])
                    if rk == 1:
                        rank_counts[1] += 1
                    elif rk == 2:
                        rank_counts[2] += 1
                    elif rk <= 10:
                        rank_counts["3-10"] += 1
                    else:
                        rank_counts[">10"] += 1
                    if int(top_wrong[j]) == int(h[j]):
                        self_is_top_wrong += 1
                    if rk > 1:
                        beaten += 1
                        if int(top[j]) == int(h[j]):
                            beaten_by_self += 1
        return {
            "n": n,
            "P(rank=1)": rank_counts[1] / n,
            "P(rank=2)": rank_counts[2] / n,
            "P(rank 3-10)": rank_counts["3-10"] / n,
            "P(rank>10)": rank_counts[">10"] / n,
            "P(top wrong cand = self)": self_is_top_wrong / n,
            "P(beaten)": beaten / n,
            "P(beaten by self | beaten)": (beaten_by_self / beaten) if beaten else float("nan"),
            "MRR (standard filtered)": mrr_std_sum / n,
            "H@1 (standard filtered)": h1_std_sum / n,
            "MRR (self-excluded eval)": mrr_ex_sum / n,
            "H@1 (self-excluded eval)": h1_ex_sum / n,
        }

    def run(self, args):
        for run, ds, label in self.PAIRS:
            run_dir = EXP / run  # ExpDir, not os.path.join: must prefer Experiments/paper/
            graph = os.path.join(KGS, ds, "full_graph.txt")
            if not os.path.isdir(run_dir) or not os.path.exists(graph):
                print(f"SKIP {label}: missing "
                      f"{'run dir' if not os.path.isdir(run_dir) else 'graph'}")
                continue
            res = self.analyze(str(run_dir), graph)
            print(f"\n== {label}  (n={res['n']})")
            for k, v in res.items():
                if k != "n":
                    print(f"   {k:32s} {v:.4f}")


ANALYSES = {
    "edge-cycle-vs-rank": EdgeCycleVsRank,
    "pattern-placement": PatternPlacement,
    "self-candidate-ranks": SelfCandidateRanks,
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
