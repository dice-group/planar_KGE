#!/usr/bin/env python3
"""road_symmetry_slice.py -- separating the two routes to the road collapse.

A road network carries both structural properties the paper blames for the
translational deficit at once: many cycles over a 30--47 relation vocabulary
(the cyclic route of Sections 5--6.4), and a majority of segments stored in
both directions under one relation name (the symmetric-pair route of the
antiparallel-pair identity). The aggregate city numbers cannot tell them
apart.

This splits the full-graph realization set of each city in two:

  symmetric      triples (h, r, t) whose reverse (t, r, h) carries the SAME
                 relation name and is also in the graph
  non-symmetric  everything else

and reports filtered MRR / Hits@1 / Hits@3 / Hits@10 on each slice, plus the
premise rate P_self on each slice. The filter index is always built from the
whole graph -- only the evaluated rows are restricted, so this is a slice of
the paper's own realization protocol and not a different one.

If the translational models are still at the floor on the non-symmetric slice
(largest on Paris, 63.9% of its triples) then the symmetric-pair route is not
what drives the collapse. If they recover on it, the road result decomposes.

    .venv/bin/python src/evaluation/road_symmetry_slice.py \
        --out paper_exp/08_realworld_roads/results/symmetry_slice.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.evaluator import _index, _read_triples, _vocab  # noqa: E402
from evaluation.fast_evaluator import FastEvaluator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "paper_exp" / "08_realworld_roads" / "results"
EXPS = ROOT / "Experiments"
CITIES = ("berlin", "rome", "paris")
MODELS = ("TransE", "TransH", "RotatE", "MuRE", "DistMult", "ComplEx")


def seed_runs(city: str, model: str) -> list[Path]:
    """The five seeds of one city/model cell, in seed order. Seed 0 is the
    original base run under Experiments/realkg_base; 1--4 were filled in by
    two later top-up sweeps under their own directories, so they are
    collected by glob rather than by pattern. paper_exp mirrors these but
    carries only the reports, not the checkpoints."""
    runs = [EXPS / "realkg_base" / f"{city}_{model}_nr050_e300_d32_real"]
    for s in range(1, 5):
        runs += sorted(EXPS.glob(
            f"cities_*/cities_*__{city}_{model}_ns50_d32_e300_s{s}_real"))
    return [p for p in runs if (p / "model.pt").exists()]


def symmetric_mask(triples: list[tuple]) -> np.ndarray:
    """True where (t, r, h) is in the graph under the same relation name.
    Reflexive triples (h == t) are their own reverse and are excluded."""
    present = set(triples)
    return np.fromiter(((t, r, h) in present and h != t for h, r, t in triples),
                       dtype=bool, count=len(triples))


def score_run(run_dir: Path, graph_path: Path) -> dict:
    """FastEvaluator.score's halve-and-retry wrapper around _score_run. The
    generic head-scoring path materializes a batch x chunk score block, which
    on a shared GPU can lose to fragmentation even at a driver-informed
    estimate."""
    ev = FastEvaluator(str(run_dir))
    batch_size, chunk_size = ev._auto_batch(), 4096
    while True:
        try:
            return _score_run(ev, graph_path, batch_size, chunk_size)
        except torch.cuda.OutOfMemoryError:
            if batch_size <= 8:
                raise
            batch_size, chunk_size = max(8, batch_size // 2), max(512, chunk_size // 2)
            torch.cuda.empty_cache()
            print(f"    OOM, retrying at batch={batch_size} chunk={chunk_size}",
                  flush=True)


@torch.no_grad()
def _score_run(ev: FastEvaluator, graph_path: Path, batch_size: int,
               chunk_size: int) -> dict:
    """Per-triple tail and head ranks over the whole graph, plus the two
    per-triple flags P_self needs. Mirrors FastEvaluator._score_at, which
    aggregates the same ranks instead of returning them."""
    dev = ev.device

    triples = _read_triples(str(graph_path))
    idx = _index(triples, ev.entity_to_idx, ev.relation_to_idx)
    er_vocab = _vocab(idx, (0, 1), 2)
    re_vocab = _vocab(idx, (1, 2), 0)
    n = idx.shape[0]

    t_rows, t_cols = ev._filter_index(idx, er_vocab, (0, 1), 2)
    h_rows, h_cols = ev._filter_index(idx, re_vocab, (1, 2), 0)

    E1 = torch.as_tensor(idx[:, 0], dtype=torch.long, device=dev)
    R = torch.as_tensor(idx[:, 1], dtype=torch.long, device=dev)
    E2 = torch.as_tensor(idx[:, 2], dtype=torch.long, device=dev)

    tail_ranks = torch.empty(n, dtype=torch.long, device=dev)
    head_ranks = torch.empty(n, dtype=torch.long, device=dev)
    self_wins = torch.empty(n, dtype=torch.bool, device=dev)

    for b0 in range(0, n, batch_size):
        b1 = min(b0 + batch_size, n)
        e1, r, e2 = E1[b0:b1], R[b0:b1], E2[b0:b1]

        tail_scores = ev.model.forward_k_vs_all(torch.stack((e1, r), dim=1))
        rows = torch.arange(b1 - b0, device=dev)
        self_wins[b0:b1] = tail_scores[rows, e1] > tail_scores[rows, e2]
        tail_ranks[b0:b1] = ev._ranks(
            tail_scores, e2, *ev._slice_filter(t_rows, t_cols, b0, b1, dev))

        if ev.has_reciprocal:
            r_inv = torch.as_tensor([ev._rel_inverse_idx[int(x)] for x in r.tolist()],
                                    dtype=torch.long, device=dev)
            head_scores = ev.model.forward_k_vs_all(torch.stack((e2, r_inv), dim=1))
        else:
            head_scores = ev._head_scores(r, e2, chunk_size)
        head_ranks[b0:b1] = ev._ranks(
            head_scores, e1, *ev._slice_filter(h_rows, h_cols, b0, b1, dev))

    # P_self is defined over rows where the self candidate is both distinct
    # from the target and unmasked by the filter -- see selfcand_realkg.py.
    masked = np.fromiter(
        (int(idx[j, 0]) in (er_vocab.get((int(idx[j, 0]), int(idx[j, 1]))) or ())
         for j in range(n)), dtype=bool, count=n)
    eligible = (idx[:, 0] != idx[:, 2]) & ~masked

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {"tail": tail_ranks.cpu().numpy(), "head": head_ranks.cpu().numpy(),
            "self_wins": self_wins.cpu().numpy(), "eligible": eligible}


def slice_metrics(res: dict, sel: np.ndarray) -> dict:
    ranks = np.concatenate((res["tail"][sel], res["head"][sel])).astype(np.float64)
    elig = res["eligible"] & sel
    return {"n": int(sel.sum()),
            "MRR": float((1.0 / ranks).mean()),
            "H@1": float((ranks <= 1).mean()),
            "H@3": float((ranks <= 3).mean()),
            "H@10": float((ranks <= 10).mean()),
            "P_self": float(res["self_wins"][elig].mean()) if elig.sum() else None,
            "n_eligible": int(elig.sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "symmetry_slice.json"))
    ap.add_argument("--cities", nargs="*", default=list(CITIES))
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    args = ap.parse_args()

    out: dict = {}
    for city in args.cities:
        graph = ROOT / "KGs" / "osm_cities" / city / "full_graph.txt"
        triples = _read_triples(str(graph))
        sym = symmetric_mask(triples)
        out.setdefault("_graphs", {})[city] = {
            "n_triples": len(triples), "n_symmetric": int(sym.sum()),
            "symmetric_fraction": float(sym.mean())}
        print(f"{city}: {sym.sum()}/{len(triples)} symmetric "
              f"({100 * sym.mean():.1f}%)", flush=True)

        for model in args.models:
            runs = seed_runs(city, model)
            if not runs:
                print(f"  {model}: no runs", flush=True)
                continue
            per_seed: dict = defaultdict(list)
            for run in runs:
                res = score_run(run, graph)
                for name, sel in (("all", np.ones_like(sym)),
                                  ("symmetric", sym), ("non_symmetric", ~sym)):
                    per_seed[name].append(slice_metrics(res, sel))
                print(f"  {model} {run.name}: "
                      f"H@1 all={per_seed['all'][-1]['H@1']:.4f} "
                      f"nonsym={per_seed['non_symmetric'][-1]['H@1']:.4f}",
                      flush=True)
            cell = {}
            for name, rows in per_seed.items():
                cell[name] = {"n_seeds": len(rows), "n": rows[0]["n"],
                              "n_eligible": rows[0]["n_eligible"]}
                for key in ("MRR", "H@1", "H@3", "H@10", "P_self"):
                    vals = [r[key] for r in rows if r[key] is not None]
                    cell[name][key] = float(np.mean(vals)) if vals else None
                    cell[name][key + "_sd"] = float(np.std(vals, ddof=0)) if vals else None
            out[f"{city}/{model}"] = cell
            Path(args.out).write_text(json.dumps(out, indent=1))

    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
