#!/usr/bin/env python3
"""selfcand_realkg.py -- the self-candidate rate P_self on a real-KG checkpoint.

`mechanism_probes.py` already computes this family of numbers, but only for a
hardcoded list of synthetic cells and with per-row Python loops over the
candidate set -- minutes per run on WN18RR, hours on FB15k-237. This is the
same quantity computed the way `fast_evaluator` computes ranks: on the GPU,
with the filter index built once in numpy.

WHAT IS MEASURED. For a test triple (h, r, t) scored in the TAIL direction,
the *self candidate* is the head entity h occupying a slot in its own
candidate list. Define

    P_self = P[ phi(h, r, h) > phi(h, r, t) ]

over eligible test rows. The paper's bound is Hits@1 <= 1 - P_self: whenever
the self candidate outscores the true tail, the true tail cannot rank first.
This script reports both sides so the bound can be checked rather than
asserted.

ELIGIBILITY, and why it is not the whole test set:

  * h == t rows are dropped. The self candidate IS the target there, so the
    comparison is vacuous (phi(h,r,h) > phi(h,r,h) is false by definition)
    and counting them would dilute P_self toward 0.
  * Rows where (h, r, h) is a known-true triple in the full graph are
    dropped from the `filtered` variant. Standard filtered evaluation masks
    known-true non-target candidates to -inf, so on those rows the self
    candidate is masked and provably cannot beat the target -- it is not a
    threat, and including it would again dilute P_self.

Both variants are reported: `P_self_raw` over all h != t rows (the geometric
statement -- does the self candidate win the comparison), and `P_self` over
rows where it is additionally unmasked (the statement that binds Hits@1).
On graphs with no reflexive edges these coincide.

    .venv/bin/python src/evaluation/selfcand_realkg.py \
        --runs 'Experiments/pilot_realkg/wn18rr_*_uniform_s*' \
        --out Experiments/pilot_realkg/selfcand.json
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.evaluator import _read_triples, _index, _vocab  # noqa: E402
from evaluation.fast_evaluator import FastEvaluator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def self_candidate_rate(run_dir: str, graph_path: str, eval_path: str,
                        batch_size: int | None = None,
                        device: str | None = None) -> dict:
    ev = FastEvaluator(run_dir, device=device)
    dev = ev.device
    if batch_size is None:
        batch_size = ev._auto_batch()

    full_idx = _index(_read_triples(graph_path), ev.entity_to_idx, ev.relation_to_idx)
    er_vocab = _vocab(full_idx, (0, 1), 2)          # (h, r) -> known tails
    eval_idx = _index(_read_triples(eval_path), ev.entity_to_idx, ev.relation_to_idx)
    n = eval_idx.shape[0]

    # Which rows have the self candidate masked by the filter, i.e. (h,r,h)
    # is itself a known-true triple. Vectorless but done once, not per batch.
    masked_self = np.fromiter(
        (int(eval_idx[j, 0]) in (er_vocab.get((int(eval_idx[j, 0]),
                                               int(eval_idx[j, 1]))) or ())
         and int(eval_idx[j, 0]) != int(eval_idx[j, 2])
         for j in range(n)), dtype=bool, count=n)

    t_rows, t_cols = ev._filter_index(eval_idx, er_vocab, (0, 1), 2)

    E1 = torch.as_tensor(eval_idx[:, 0], dtype=torch.long, device=dev)
    R = torch.as_tensor(eval_idx[:, 1], dtype=torch.long, device=dev)
    E2 = torch.as_tensor(eval_idx[:, 2], dtype=torch.long, device=dev)

    self_gt = torch.zeros(n, dtype=torch.bool, device=dev)   # phi(h,r,h) > phi(h,r,t)
    ranks = torch.empty(n, dtype=torch.long, device=dev)
    top_is_self = torch.zeros(n, dtype=torch.bool, device=dev)

    bs = batch_size
    b0 = 0
    while b0 < n:
        b1 = min(b0 + bs, n)
        try:
            e1, r, e2 = E1[b0:b1], R[b0:b1], E2[b0:b1]
            scores = ev.model.forward_k_vs_all(torch.stack((e1, r), dim=1))
            tgt = scores.gather(1, e2.view(-1, 1)).squeeze(1)
            slf = scores.gather(1, e1.view(-1, 1)).squeeze(1)
            self_gt[b0:b1] = slf > tgt
            # `_ranks` masks known-true non-targets IN PLACE and restores the
            # target, so after it returns `scores` is already the filtered
            # candidate field and argmax over it is the filtered top-1.
            ranks[b0:b1] = ev._ranks(scores, e2,
                                     *ev._slice_filter(t_rows, t_cols, b0, b1, dev))
            top_is_self[b0:b1] = scores.argmax(dim=1) == e1
            b0 = b1
        except torch.cuda.OutOfMemoryError:
            if bs <= 8:
                raise
            bs = max(8, bs // 2)
            torch.cuda.empty_cache()
            print(f"[selfcand] OOM, retrying at batch={bs}", flush=True)

    sg = self_gt.cpu().numpy()
    rk = ranks.cpu().numpy()
    tis = top_is_self.cpu().numpy()
    h_eq_t = eval_idx[:, 0] == eval_idx[:, 2]

    raw_elig = ~h_eq_t
    bind_elig = raw_elig & ~masked_self
    return {
        "run": Path(run_dir).name,
        "n_eval": int(n),
        "n_h_eq_t": int(h_eq_t.sum()),
        "n_self_masked": int(masked_self.sum()),
        "P_self_raw": float(sg[raw_elig].mean()) if raw_elig.any() else float("nan"),
        "P_self": float(sg[bind_elig].mean()) if bind_elig.any() else float("nan"),
        "P_top1_is_self": float(tis.mean()),
        "H@1_tail": float((rk == 1).mean()),
        "MRR_tail": float((1.0 / rk).mean()),
        "bound_slack": float(1.0 - (sg[bind_elig].mean() if bind_elig.any() else 0.0)
                             - (rk == 1).mean()),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="glob over run dirs")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default=None,
                    help="force a device, e.g. cpu, to stay off a busy GPU")
    a = ap.parse_args()

    rows = []
    for run in sorted(glob.glob(a.runs)):
        cfg_p = Path(run) / "train_config.json"
        if not cfg_p.exists():
            print(f"skip {run}: no train_config.json", flush=True)
            continue
        cfg = json.loads(cfg_p.read_text())
        base = Path(cfg["dataset"])
        if not base.is_absolute():
            base = ROOT / cfg["dataset"]
        graph, ev_path = str(base / "full_graph.txt"), str(base / "test.txt")
        try:
            r = self_candidate_rate(run, graph, ev_path, device=a.device)
        except Exception as e:                       # keep going over a sweep
            print(f"FAIL {Path(run).name}: {type(e).__name__}: {e}", flush=True)
            continue
        r["dataset"], r["model"] = cfg["dataset"], cfg["model"]
        r["sampler"] = (cfg.get("extra") or {}).get("sampler_mode", "")
        r["seed"] = cfg.get("seed")
        rows.append(r)
        print(f"{r['run']:38s} P_self={r['P_self']:.4f} "
              f"H@1={r['H@1_tail']:.4f} slack={r['bound_slack']:+.4f}", flush=True)

    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {a.out} ({len(rows)} runs)")


if __name__ == "__main__":
    sys.exit(main())
