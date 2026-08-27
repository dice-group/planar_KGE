"""Local filtered link-prediction evaluator: load the trained model
directly (no dicee.KGE wrapper, no er_vocab.p/re_vocab.p side files) and
score it with our own batched, vectorized filtered-ranking loop.

  realization    -- score full_graph.txt -> Train MRR (representability;
                     the closure identity's floor on it).
  generalization -- score test.txt -> Test MRR (held-out inference).

Two explicit evaluation pathways, selected by the run's own recorded
scoring_technique (configuration.json) against
exp_runner.trainer.RECIPROCAL_SCORING_TECHNIQUES -- not by inspecting
relation_to_idx for "_inverse" names at eval time:

  _evaluate_reciprocal -- scoring techniques trained with reciprocal
    triples (KvsAll: exp_runner.trainer.Trainer adds (t, r_inverse, h)
    alongside every (h, r, t)). Both directions are
    one-shot forward_k_vs_all: tail via (h, r), head via (t, r_inverse) --
    rank the true head among the "tails" of the reciprocal query. This is
    both faster and the standard evaluation for a reciprocally-trained
    model.
  _evaluate_explicit -- everything else (e.g. NegSample, which never adds
    reciprocal triples). Tail direction is one-shot forward_k_vs_all; head
    direction has no r_inverse to fall back on, so it uses a chunked
    generic triple-scorer, mirroring dicee's own evaluate_lp
    (dicee/evaluation/link_prediction.py).

Either way MRR is the mean of the 2N per-direction reciprocal ranks, H@k
the fraction of those 2N ranks <= k -- matching dicee's own convention,
which is always bidirectional (scoring the tail direction alone would
undercount).

This is the only place MRR is computed in the minimal build: exp_runner
trains with eval_model=None (except to trigger reciprocal augmentation --
see the trainers), so this module is the sole source of the report, not a
duplicate of dicee's internal evaluator.

score()/evaluate() always include a per-relation-role MRR/H@k breakdown,
bucketed from the same ranks the aggregate metric already computes.
"""

import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from exp_runner.trainer import RECIPROCAL_SCORING_TECHNIQUES
from patternkg import naming


def _read_triples(path: str) -> list[tuple]:
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3:
                rows.append(tuple(parts))
    return rows


def _index(triples: list[tuple], entity_to_idx: dict, relation_to_idx: dict) -> np.ndarray:
    return np.array([(entity_to_idx[h], relation_to_idx[r], entity_to_idx[t])
                     for h, r, t in triples], dtype=np.int64)


def _vocab(idx_triples: np.ndarray, key_cols: tuple[int, int], val_col: int) -> dict:
    """Generic (col_a, col_b) -> [val, ...] filter-set builder: er_vocab is
    _vocab(idx, (0, 1), 2) ((head, rel) -> tails); re_vocab is
    _vocab(idx, (1, 2), 0) ((rel, tail) -> heads)."""
    a, b = key_cols
    vocab: dict = {}
    for row in idx_triples:
        vocab.setdefault((int(row[a]), int(row[b])), []).append(int(row[val_col]))
    return vocab


def _role_of(rel: str) -> str:
    """naming.role_of, plus: a dicee-added reciprocal relation
    ("<rel>_inverse", see exp_runner.trainer.RECIPROCAL_SCORING_TECHNIQUES)
    inherits its base relation's role -- naming.py doesn't know about
    dicee's reciprocal augmentation, so that part stays here rather than in
    the shared classifier splits.py also uses."""
    if rel.endswith("_inverse"):
        return _role_of(rel[:-len("_inverse")])
    return naming.role_of(rel)


def _new_totals() -> dict:
    return {"rr_sum": 0.0, "hits1": 0, "hits3": 0, "hits10": 0, "n": 0}


def _bump(totals: dict, rank: float) -> None:
    totals["rr_sum"] += 1.0 / rank
    totals["hits1"] += rank <= 1
    totals["hits3"] += rank <= 3
    totals["hits10"] += rank <= 10


def _finalize(totals: dict) -> dict:
    denom = totals["n"] * 2
    return {"H@1": totals["hits1"] / denom, "H@3": totals["hits3"] / denom,
           "H@10": totals["hits10"] / denom, "MRR": totals["rr_sum"] / denom,
           "n_triples": totals["n"]}


class Evaluator:
    """Loads model.pt + entity/relation vocab from run_dir directly via
    kge_models.io.load_model, and scores link prediction with our own
    batched loop -- no dicee.KGE object, no er_vocab.p/re_vocab.p side
    files."""

    def __init__(self, run_dir: str):
        from kge_models.io import load_model

        self.run_dir = run_dir
        with open(os.path.join(run_dir, "configuration.json")) as f:
            config = json.load(f)
        model, (entity_to_idx, relation_to_idx) = load_model(run_dir)
        self._setup(model, entity_to_idx, relation_to_idx, config.get("scoring_technique"))

    @classmethod
    def from_model(cls, model, entity_to_idx: dict, relation_to_idx: dict,
                   scoring_technique: str) -> "Evaluator":
        """In-memory construction, no run_dir/disk round-trip -- for scoring
        a model that's still training (exp_runner.trainer.Trainer's periodic
        --eval-every-n-epochs/--eval-at-epochs checkpoints). Only .score()
        is meaningful on an instance built this way; .evaluate() writes to
        self.run_dir, which this path leaves None."""
        self = cls.__new__(cls)
        self.run_dir = None
        self._setup(model, entity_to_idx, relation_to_idx, scoring_technique)
        return self

    def _setup(self, model, entity_to_idx: dict, relation_to_idx: dict,
              scoring_technique: str) -> None:
        self.model = model
        self.model.eval()
        self.entity_to_idx, self.relation_to_idx = entity_to_idx, relation_to_idx
        self.idx_to_relation = {idx: name for name, idx in self.relation_to_idx.items()}
        self.has_reciprocal = scoring_technique in RECIPROCAL_SCORING_TECHNIQUES
        if self.has_reciprocal:
            # Every reciprocal relation is named "<relation>_inverse",
            # applied uniformly to all relations when triggered.
            self._rel_inverse_idx = {
                idx: self.relation_to_idx[name + "_inverse"]
                for name, idx in self.relation_to_idx.items()
                if not name.endswith("_inverse")
            }

    def score(self, graph_path: str, eval_path: str, batch_size: int = 256,
             chunk_size: int = 1000) -> dict:
        """Filtered MRR/H@k (+ by_role breakdown) for the triples in
        `eval_path`, filtered against the whole graph at `graph_path`. No
        side effects (no eval_report.json write) -- the building block both
        `evaluate()` (the canonical, cached, protocol-driven report) and
        main.py's post-training --eval_model logging (which may score
        train.txt AND test.txt in one run, so it can't share evaluate()'s
        one-report-per-call shape) call directly."""
        full_idx = _index(_read_triples(graph_path), self.entity_to_idx, self.relation_to_idx)
        er_vocab = _vocab(full_idx, (0, 1), 2)   # (head, rel) -> tails
        re_vocab = _vocab(full_idx, (1, 2), 0)   # (rel, tail) -> heads
        eval_idx = _index(_read_triples(eval_path), self.entity_to_idx, self.relation_to_idx)

        loader = self._build_loader(eval_idx, batch_size)
        if self.has_reciprocal:
            totals, by_role = self._evaluate_reciprocal(loader, er_vocab, re_vocab)
        else:
            totals, by_role = self._evaluate_explicit(loader, er_vocab, re_vocab, chunk_size)
        return {"eval_file": os.path.basename(eval_path), "n_triples": len(eval_idx),
               **_finalize(totals),
               "by_role": {role: _finalize(t) for role, t in sorted(by_role.items())}}

    def evaluate(self, graph_path: str, protocol: str, eval_path: str | None = None,
                batch_size: int = 256, chunk_size: int = 1000) -> dict:
        """The canonical, cached report (written to eval_report.json):
        Train MRR for realization (graph_path itself is the eval set), Test
        MRR for generalization (eval_path -- required, test.txt). `graph_path`
        is always the full-closure triples file backing the filtered-ranking
        vocab. Both paths already resolved by the caller (main.py's
        dataset_paths(), from --dataset_dir + --protocol)."""
        if protocol == "realization":
            eval_file = graph_path
        else:
            if eval_path is None:
                raise ValueError("generalization protocol requires eval_path (test.txt)")
            eval_file = eval_path

        report = {"protocol": protocol,
                 **self.score(graph_path, eval_file, batch_size, chunk_size)}
        with open(os.path.join(self.run_dir, "eval_report.json"), "w") as f:
            json.dump(report, f, indent=2)
        return report

    @staticmethod
    def _build_loader(idx_triples: np.ndarray, batch_size: int) -> DataLoader:
        heads = torch.as_tensor(idx_triples[:, 0], dtype=torch.long)
        rels = torch.as_tensor(idx_triples[:, 1], dtype=torch.long)
        tails = torch.as_tensor(idx_triples[:, 2], dtype=torch.long)
        return DataLoader(TensorDataset(heads, rels, tails), batch_size=batch_size, shuffle=False)

    @staticmethod
    def _filtered_ranks(scores: torch.Tensor, query_keys: list, target_idx: torch.Tensor,
                        vocab: dict) -> torch.Tensor:
        """Zero out (to -inf) every known-true candidate other than the
        query's own target, then rank = 1 + #candidates scoring strictly
        higher than the (unfiltered) target score."""
        target_scores = scores.gather(1, target_idx.view(-1, 1)).squeeze(1)
        row_ids, col_ids = [], []
        for j, key in enumerate(query_keys):
            tgt = int(target_idx[j])
            for idx in vocab.get(key, ()):
                if idx != tgt:
                    row_ids.append(j)
                    col_ids.append(idx)
        if row_ids:
            rows = torch.as_tensor(row_ids, dtype=torch.long, device=scores.device)
            cols = torch.as_tensor(col_ids, dtype=torch.long, device=scores.device)
            scores[rows, cols] = float("-inf")
        scores.scatter_(1, target_idx.view(-1, 1), target_scores.view(-1, 1))
        return (scores > target_scores.unsqueeze(1)).sum(dim=1) + 1

    def _accumulate(self, r_idx: torch.Tensor, tail_ranks: torch.Tensor,
                    head_ranks: torch.Tensor, totals: dict, by_role: dict) -> None:
        """Bump the aggregate totals and, per triple, the role-bucketed
        totals for both its ranks (computed from ranks this module already
        has instead of a second scoring pass)."""
        tail_list, head_list = tail_ranks.tolist(), head_ranks.tolist()
        for i, r in enumerate(r_idx.tolist()):
            role = _role_of(self.idx_to_relation[r])
            role_totals = by_role.setdefault(role, _new_totals())
            for ranks, t in ((totals, tail_list[i]), (totals, head_list[i]),
                            (role_totals, tail_list[i]), (role_totals, head_list[i])):
                _bump(ranks, t)
            totals["n"] += 1
            role_totals["n"] += 1

    @torch.no_grad()
    def _evaluate_reciprocal(self, data_loader: DataLoader, er_vocab: dict,
                             re_vocab: dict) -> tuple[dict, dict]:
        """Pathway for RECIPROCAL_SCORING_TECHNIQUES: both directions are
        one-shot forward_k_vs_all -- tail via (h, r), head via
        (t, r_inverse). No chunked candidate scoring at all."""
        device = next(self.model.parameters()).device
        totals, by_role = _new_totals(), {}

        for e1_idx, r_idx, e2_idx in data_loader:
            e1_idx, r_idx, e2_idx = e1_idx.to(device), r_idx.to(device), e2_idx.to(device)

            hr = torch.stack((e1_idx, r_idx), dim=1)
            tail_scores = self.model.forward_k_vs_all(hr)
            tail_keys = list(zip(e1_idx.tolist(), r_idx.tolist()))
            tail_ranks = self._filtered_ranks(tail_scores, tail_keys, e2_idx, er_vocab)

            r_inv_idx = torch.tensor([self._rel_inverse_idx[int(r)] for r in r_idx],
                                     dtype=torch.long, device=device)
            tr = torch.stack((e2_idx, r_inv_idx), dim=1)
            head_scores = self.model.forward_k_vs_all(tr)
            head_keys = list(zip(r_idx.tolist(), e2_idx.tolist()))
            head_ranks = self._filtered_ranks(head_scores, head_keys, e1_idx, re_vocab)

            self._accumulate(r_idx, tail_ranks, head_ranks, totals, by_role)

        return totals, by_role

    @torch.no_grad()
    def _evaluate_explicit(self, data_loader: DataLoader, er_vocab: dict, re_vocab: dict,
                           chunk_size: int = 1000) -> tuple[dict, dict]:
        """Pathway for every other scoring technique (no reciprocal
        relations to fall back on): tail direction one-shot
        forward_k_vs_all, head direction a chunked generic triple-scorer --
        matching dicee's own evaluate_lp (bidirectional)."""
        device = next(self.model.parameters()).device
        num_entities = len(self.entity_to_idx)
        all_entities = torch.arange(num_entities, dtype=torch.long, device=device)
        totals, by_role = _new_totals(), {}

        for e1_idx, r_idx, e2_idx in data_loader:
            e1_idx, r_idx, e2_idx = e1_idx.to(device), r_idx.to(device), e2_idx.to(device)
            bsz = e1_idx.size(0)

            hr = torch.stack((e1_idx, r_idx), dim=1)
            tail_scores = self.model.forward_k_vs_all(hr)
            tail_keys = list(zip(e1_idx.tolist(), r_idx.tolist()))
            tail_ranks = self._filtered_ranks(tail_scores, tail_keys, e2_idx, er_vocab)

            head_scores = torch.empty(bsz, num_entities, device=device)
            for c0 in range(0, num_entities, chunk_size):
                c1 = min(c0 + chunk_size, num_entities)
                chunk = all_entities[c0:c1]
                cs = chunk.size(0)
                x = torch.stack((chunk.repeat(bsz),
                                r_idx.repeat_interleave(cs),
                                e2_idx.repeat_interleave(cs)), dim=1)
                head_scores[:, c0:c1] = self.model(x).view(bsz, cs)
            head_keys = list(zip(r_idx.tolist(), e2_idx.tolist()))
            head_ranks = self._filtered_ranks(head_scores, head_keys, e1_idx, re_vocab)

            self._accumulate(r_idx, tail_ranks, head_ranks, totals, by_role)

        return totals, by_role
