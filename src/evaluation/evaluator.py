"""Local filtered link-prediction evaluator, based on the `Evaluator` class
sketched in dice_idea.py: load the trained model directly (no dicee.KGE
wrapper, no er_vocab.p/re_vocab.p side files) and score it with our own
batched, vectorized filtered-ranking loop.

  realization    -- score full_graph.txt -> Train MRR (representability;
                     Theorem 1's closure floor).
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
the fraction of those 2N ranks <= k -- dice_idea.py's sketch only scored
the tail direction, which undercounts against dicee's own (and this
project's historical) MRR, which is always bidirectional.

This is the only place MRR is computed in the minimal build: exp_runner
trains with eval_model=None (except to trigger reciprocal augmentation --
see the trainers), so this module is the sole source of the report, not a
duplicate of dicee's internal evaluator.

Two diagnostic extensions, both reusing this module's already-loaded model
and already-computed ranks instead of a separate scoring pass:

  score()/evaluate() always include a per-relation-role MRR/H@k breakdown,
    bucketed from the same ranks the aggregate metric already computes.
  closure_diagnostics() -- relation-norm-by-role plus the cycle-participation
    vs trained-norm correlation: Theorem 1 / Lemma 2's prediction that
    relation norms fall as cyclic constraint load accumulates. Also reports
    rho_card_ceiling (hub-incident edge fraction) -- the quantity
    families.py's HubStar family holds ~flat while dialing beta via
    extra_chords, so this and beta together are the reading for a HubStar
    sweep.
  coincidence_diagnostics() -- entity-coincidence embedding collapse via
    non-transitive direct groups (entities sharing a (head,relation) or
    (relation,tail) pair, without taking the transitive closure, which
    would dilute the grouping): does that sharing -- cardinality's
    delta-driving mechanism -- actually pull entities together in
    embedding space?
"""

import json
import os
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from exp_runner.trainer import RECIPROCAL_SCORING_TECHNIQUES
from patternkg import naming
from patternkg.topology import K_MIN_HUB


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


def _direct_coincidence_groups(triples: list[tuple]) -> tuple[list[set], set]:
    """Raw (head,relation)->tails and (relation,tail)->heads groups, size>=2,
    with NO merging across different groups (patternkg/diagnostics/
    direct_coincidence.py -- deliberately not union-find, which over-merges
    via transitive closure and dilutes the collapse signal)."""
    by_hr, by_rt = defaultdict(set), defaultdict(set)
    entities = set()
    for h, r, t in triples:
        entities.add(h)
        entities.add(t)
        by_hr[(h, r)].add(t)
        by_rt[(r, t)].add(h)
    groups = [g for g in by_hr.values() if len(g) >= 2] + \
             [g for g in by_rt.values() if len(g) >= 2]
    return groups, entities


class Evaluator:
    """Loads model.pt + entity/relation vocab from run_dir directly -- via
    kge_models.io.load_model for a run trained under exp_runner.trainer's
    local engine, dicee.static_funcs.load_model (the same loader dicee.KGE
    uses internally) for one trained under the dicee engine, selected by
    configuration.json's "engine" field -- and scores link prediction with
    our own batched loop either way -- no dicee.KGE object, no
    er_vocab.p/re_vocab.p side files."""

    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        with open(os.path.join(run_dir, "configuration.json")) as f:
            config = json.load(f)
        if config.get("engine") == "dicee":
            from dicee.static_funcs import load_model
        else:
            from kge_models.io import load_model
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
            # dicee names every reciprocal relation "<relation>_inverse",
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
        totals for both its ranks (patternkg/diagnostics/
        role_link_prediction.py's breakdown, computed from ranks this
        module already has instead of a second scoring pass)."""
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
        structured after dice_idea.py's
        Evaluator.evaluate_link_prediction_performance (tail-only) extended
        to match dicee's own evaluate_lp (bidirectional)."""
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

    def per_triple_ranks(self, triples: list[tuple], graph_path: str,
                        chunk_size: int = 1000) -> list:
        """Aligned (tail_rank, head_rank) per input triple (None for a triple
        with an OOV entity/relation), filtered against the whole graph at
        `graph_path` -- same scoring/filtering as score()/evaluate(), but
        returns PER-TRIPLE ranks instead of aggregating into totals/by_role.
        For joining a per-instance covariate (e.g. a pattern instance's edge
        cycle-participation count, from pattern_registry.json) against the
        rank of that SPECIFIC held-out triple, which score()'s bucketed
        totals can't give you. Reuses _filtered_ranks (the same ranking
        primitive _evaluate_reciprocal/_evaluate_explicit call) rather than a
        separate scoring path."""
        full_idx = _index(_read_triples(graph_path), self.entity_to_idx, self.relation_to_idx)
        er_vocab = _vocab(full_idx, (0, 1), 2)
        re_vocab = _vocab(full_idx, (1, 2), 0)

        kept_idx, kept = [], []
        for i, (h, r, t) in enumerate(triples):
            if h in self.entity_to_idx and r in self.relation_to_idx and t in self.entity_to_idx:
                kept_idx.append(i)
                kept.append((h, r, t))
        if not kept:
            return [None] * len(triples)

        eval_idx = _index(kept, self.entity_to_idx, self.relation_to_idx)
        loader = self._build_loader(eval_idx, batch_size=256)
        device = next(self.model.parameters()).device
        tail_ranks: list = []
        head_ranks: list = []

        with torch.no_grad():
            if self.has_reciprocal:
                for e1_idx, r_idx, e2_idx in loader:
                    e1_idx, r_idx, e2_idx = e1_idx.to(device), r_idx.to(device), e2_idx.to(device)
                    hr = torch.stack((e1_idx, r_idx), dim=1)
                    tail_scores = self.model.forward_k_vs_all(hr)
                    tail_keys = list(zip(e1_idx.tolist(), r_idx.tolist()))
                    tail_ranks += self._filtered_ranks(tail_scores, tail_keys, e2_idx, er_vocab).tolist()

                    r_inv_idx = torch.tensor([self._rel_inverse_idx[int(r)] for r in r_idx],
                                             dtype=torch.long, device=device)
                    tr = torch.stack((e2_idx, r_inv_idx), dim=1)
                    head_scores = self.model.forward_k_vs_all(tr)
                    head_keys = list(zip(r_idx.tolist(), e2_idx.tolist()))
                    head_ranks += self._filtered_ranks(head_scores, head_keys, e1_idx, re_vocab).tolist()
            else:
                num_entities = len(self.entity_to_idx)
                all_entities = torch.arange(num_entities, dtype=torch.long, device=device)
                for e1_idx, r_idx, e2_idx in loader:
                    e1_idx, r_idx, e2_idx = e1_idx.to(device), r_idx.to(device), e2_idx.to(device)
                    bsz = e1_idx.size(0)
                    hr = torch.stack((e1_idx, r_idx), dim=1)
                    tail_scores = self.model.forward_k_vs_all(hr)
                    tail_keys = list(zip(e1_idx.tolist(), r_idx.tolist()))
                    tail_ranks += self._filtered_ranks(tail_scores, tail_keys, e2_idx, er_vocab).tolist()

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
                    head_ranks += self._filtered_ranks(head_scores, head_keys, e1_idx, re_vocab).tolist()

        out: list = [None] * len(triples)
        for j, i in enumerate(kept_idx):
            out[i] = (tail_ranks[j], head_ranks[j])
        return out

    def inversion_consistency(self) -> dict:
        """The ranking-free mediator for Theorem 1's inverse-pattern slice:
        read the exact-inverse identity directly off the trained relation
        embeddings instead of a held-out MRR, so the readout doesn't inherit
        the 8-30-triple sampling noise the inverse `by_role` slice has
        (docs/theory.md's Generalization caveat). Computed once per rI*/
        rI*_inv pair (however many edge instances realize it), not per
        triple.

          TransE: an exact inverse pair needs rho_inv = -rho (so scoring
            ||t + rho_inv - h|| reproduces ||h + rho - t|| exactly).
            consistency_error = ||rho + rho_inv||.
          ComplEx: an exact inverse pair needs rho_inv = conj(rho) (real part
            unchanged, imaginary part negated -- the identity that lets a
            single ComplEx embedding represent a relation and its inverse
            exactly, Trouillon et al. 2016). conjugacy_error =
            ||rho_inv - conj(rho)||, real/imag halves via torch.hsplit
            (dicee's ComplEx layout: embedding_dim columns are [real | imag]).

        Both reported raw and normalized by the pair's mean embedding norm
        (scale-invariant, comparable across checkpoints/dims). Returns
        {"model": ..., "pairs": [...], "mean_raw": ..., "mean_normalized": ...}
        or {"pairs": []} if the model has no rI*/rI*_inv pairs or isn't
        TransE/ComplEx."""
        model_name = type(self.model).__name__
        if model_name not in ("TransE", "ComplEx"):
            return {"model": model_name, "pairs": [], "mean_raw": float("nan"),
                    "mean_normalized": float("nan")}

        _, R = self.model.get_embeddings()
        pairs = []
        for name, idx in self.relation_to_idx.items():
            if name.startswith("rI") and not name.endswith("_inv"):
                inv_name = name + "_inv"
                if inv_name in self.relation_to_idx:
                    pairs.append((name, inv_name))
        pairs.sort()

        rows = []
        for name, inv_name in pairs:
            r = R[self.relation_to_idx[name]]
            r_inv = R[self.relation_to_idx[inv_name]]
            if model_name == "TransE":
                err = float(torch.linalg.norm(r + r_inv))
            else:  # ComplEx
                re, im = torch.hsplit(r, 2)
                conj_r = torch.cat((re, -im))
                err = float(torch.linalg.norm(r_inv - conj_r))
            scale = 0.5 * (float(torch.linalg.norm(r)) + float(torch.linalg.norm(r_inv)))
            rows.append({"r": name, "r_inv": inv_name, "raw": err,
                        "normalized": err / scale if scale > 0 else float("nan")})

        if not rows:
            return {"model": model_name, "pairs": [], "mean_raw": float("nan"),
                    "mean_normalized": float("nan")}
        return {"model": model_name, "pairs": rows,
                "mean_raw": sum(x["raw"] for x in rows) / len(rows),
                "mean_normalized": sum(x["normalized"] for x in rows) / len(rows)}

    # ------------------------------------------------------------------ #
    # Diagnostics
    # ------------------------------------------------------------------ #
    def closure_diagnostics(self, graph_path: str) -> dict:
        """Theorem 1 / Lemma 2 evidence: relation norms should fall as
        cyclic constraint load accumulates. Reuses this module's
        already-loaded model (dicee's own get_embeddings()) instead of
        re-parsing model.pt's raw state dict.

        Returns beta, rho_card_ceiling (fraction of edges incident to a
        degree>=K_MIN_HUB hub -- the cardinality-pattern capacity families.py's
        HubStar dials independently of beta, so this is the number to watch
        across a HubStar extra_chords sweep: it should stay ~flat while beta
        moves), per-relation {participation, weighted_participation, norm},
        Spearman(participation, norm) and Spearman(weighted, norm)
        (theory.md: slot/length-weighted participation predicts per-relation
        realization MRR better than raw participation), and norms
        aggregated by declared role (background/symmetric/inverse/
        cardinality)."""
        import networkx as nx
        from scipy.stats import spearmanr

        triples = _read_triples(graph_path)
        G = nx.Graph()
        edge_rels = defaultdict(set)
        for h, r, t in triples:
            if h == t:
                continue
            G.add_edge(h, t)
            edge_rels[frozenset((h, t))].add(r)
        beta = G.number_of_edges() - G.number_of_nodes() + nx.number_connected_components(G)
        degs = dict(G.degree())
        hub_edges = sum(1 for u, v in G.edges() if degs[u] >= K_MIN_HUB or degs[v] >= K_MIN_HUB)
        rho_card_ceiling = hub_edges / G.number_of_edges() if G.number_of_edges() else 0.0

        participation, weighted_participation = defaultdict(int), defaultdict(float)
        for cyc in nx.cycle_basis(G):
            k = len(cyc)
            edges = [(cyc[i], cyc[(i + 1) % k]) for i in range(k)]
            rels_on_cycle = set()
            for u, v in edges:
                rels_on_cycle |= edge_rels[frozenset((u, v))]
            slots = max(1, len(rels_on_cycle))
            for u, v in edges:
                for r in edge_rels[frozenset((u, v))]:
                    participation[r] += 1
                    weighted_participation[r] += 1.0 / slots

        _, relation_norms = self.model.get_embeddings()
        norms = {name: float(torch.linalg.norm(relation_norms[idx]))
                for name, idx in self.relation_to_idx.items()}

        by_role = defaultdict(list)
        for name, norm in norms.items():
            by_role[_role_of(name)].append(norm)
        norms_by_role = {role: {"n": len(vals), "mean_norm": sum(vals) / len(vals),
                               "min": min(vals), "max": max(vals)}
                        for role, vals in sorted(by_role.items())}

        xs = [participation.get(r, 0) for r in norms]
        xs_w = [weighted_participation.get(r, 0.0) for r in norms]
        ys = [norms[r] for r in norms]
        rho, p = spearmanr(xs, ys) if len(set(xs)) > 1 else (float("nan"), float("nan"))
        rho_w, p_w = spearmanr(xs_w, ys) if len(set(xs_w)) > 1 else (float("nan"), float("nan"))

        return {
            "beta": beta,
            "rho_card_ceiling": rho_card_ceiling,
            "n_relations": len(norms),
            "relations": {name: {"participation": participation.get(name, 0),
                                "weighted_participation": round(weighted_participation.get(name, 0.0), 4),
                                "norm": norms[name]}
                         for name in norms},
            "norms_by_role": norms_by_role,
            "spearman_participation_vs_norm": {"rho": rho, "p": p},
            "spearman_weighted_participation_vs_norm": {"rho": rho_w, "p": p_w},
        }

    def coincidence_diagnostics(self, graph_path: str, seed: int = 0) -> dict:
        """Lemma 3 / T2 evidence, embedding-space view: does sharing a
        (head,relation) or (relation,tail) with another entity (the
        mechanism the cardinality dial exercises) actually pull those
        entities' trained embeddings together? Ported from
        patternkg/diagnostics/direct_coincidence.py (the non-transitive
        successor to collapse_diagnostic.py's union-find grouping, which
        over-merges via transitive closure and dilutes the signal)."""
        import random

        triples = _read_triples(graph_path)
        groups, entities = _direct_coincidence_groups(triples)
        coincident = {e for g in groups for e in g}
        entity_embeddings, _ = self.model.get_embeddings()

        intra_dists = []
        for g in groups:
            idxs = [self.entity_to_idx[e] for e in g if e in self.entity_to_idx]
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    intra_dists.append(torch.dist(entity_embeddings[idxs[i]],
                                                  entity_embeddings[idxs[j]]).item())

        rng = random.Random(seed)
        all_idx = list(range(entity_embeddings.shape[0]))
        n_samples = min(len(intra_dists) * 3, 20000)
        inter_dists = [torch.dist(entity_embeddings[a], entity_embeddings[b]).item()
                      for a, b in (rng.sample(all_idx, 2) for _ in range(n_samples))]

        mean_intra = sum(intra_dists) / len(intra_dists) if intra_dists else float("nan")
        mean_inter = sum(inter_dists) / len(inter_dists) if inter_dists else float("nan")
        return {
            "n_entities": len(entities),
            "n_coincident_entities": len(coincident),
            "delta": 1 - len(coincident) / len(entities) if entities else float("nan"),
            "n_groups": len(groups),
            "avg_group_size": sum(len(g) for g in groups) / len(groups) if groups else 0.0,
            "n_pairs_intra": len(intra_dists),
            "mean_intra_dist": mean_intra,
            "mean_inter_dist": mean_inter,
            "collapse_ratio": mean_intra / mean_inter if mean_inter else float("nan"),
        }
