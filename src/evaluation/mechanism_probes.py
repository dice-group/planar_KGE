"""mechanism_probes.py -- microscope-level diagnostics that join per-triple
structural quantities against a trained checkpoint's own ranks, rather than
reading an eval_report.json's aggregate MRR.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.evaluator import Evaluator, _index, _read_triples, _vocab  # noqa: E402


class SelfCandidateRanks:
    """Checks the self-candidate ranking bound on an already-trained
    checkpoint; no new training. Computes, tail-direction, filtered exactly
    as Evaluator.score(): the true tail's filtered-rank distribution,
    P(top-ranked wrong candidate == query's own head), and P(beaten by
    self | beaten).
    """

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
