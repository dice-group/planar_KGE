"""Cycle-aware negative sampling: a drop-in NegSample replacement testing
whether closure-mitigation needs FULL candidate coverage (KvsAll/1vsAll,
O(|E|) per step) or just coverage of the specific candidates Theorem 1's
T3 mechanism implicates -- the query's own opposite entity (the
self-candidate collapse: `x_h + rho_r ~ x_h` as `||rho_r||` shrinks under
load) and entities sharing a fundamental cycle with the triple's relation
(the entities the closure constraint geometrically pulls together).

`HardNegativeDataset` mirrors dicee's own
`dataset_classes.TriplePredictionDataset` exactly in shape/dtype (same
`collate_fn` (x, label) contract BaseKGE.training_step consumes, same
sorted-triples storage, same one-side-per-batch corruption coin flip) --
only the SOURCE of negative entities differs -- so it plugs into the same
model/loss/optimizer code with zero changes downstream, per this
project's own reuse-dicee's-building-blocks design (see trainer.py's
docstring).

modes:
  uniform     -- byte-comparable re-implementation of TriplePredictionDataset's
                 own sampling (the apples-to-apples nr=<neg_ratio> baseline,
                 run through this same harness to rule out code-path drift).
  self_only   -- one of neg_ratio slots per positive is forced to the
                 OTHER entity of the pair (t when corrupting head, h when
                 corrupting tail: T3's exact self-candidate); the rest
                 uniform. Cheapest possible test of the mechanism alone.
  cycle_pool  -- all neg_ratio slots drawn (with replacement) from
                 build_relation_cycle_pools()'s per-relation structural
                 pool (falls back to uniform if the pool is empty/smaller
                 than desired). Tests structural targeting without singling
                 out the self-candidate.
  hybrid      -- self-candidate guaranteed (1 slot) + `structural_frac` of
                 the remainder from the cycle pool + the rest uniform (for
                 exploration/robustness against an incomplete pool). The
                 recommended design.
  exclude_self -- the isolating control for self_only: uniform over every
                 entity EXCEPT the self-candidate, EXACTLY (not by-chance
                 rejection). `uniform` at growing neg_ratio also climbs, but
                 that's confounded -- it draws the self-candidate by chance
                 with rising probability too (1-((n-1)/n)^neg_ratio, 63% at
                 neg_ratio=990 on a 1000-entity graph, not negligible). This
                 mode asks what coverage of everything ELSE buys on its own.
"""

import random
from collections import defaultdict

import networkx as nx
import numpy as np
import torch


def build_relation_cycle_pools(graph_path: str, entity_to_idx: dict,
                               relation_to_idx: dict) -> dict:
    """relation_idx -> list[entity_idx] co-occurring on any fundamental
    cycle (nx.cycle_basis of the entity skeleton) containing an edge
    labeled that relation -- same methodology as evaluation/evaluator.py's
    closure_diagnostics, but grouped by relation instead of aggregated
    into a norm-vs-participation correlation."""
    triples = [line.split("\t") for line in open(graph_path).read().splitlines()]
    G = nx.Graph()
    edge_rels = defaultdict(set)
    for h, r, t in triples:
        if h == t:
            continue
        G.add_edge(h, t)
        edge_rels[frozenset((h, t))].add(r)

    pools = defaultdict(set)
    for cyc in nx.cycle_basis(G):
        k = len(cyc)
        edges = [frozenset((cyc[i], cyc[(i + 1) % k])) for i in range(k)]
        rels_on_cycle = set()
        for e in edges:
            rels_on_cycle |= edge_rels[e]
        if not rels_on_cycle:
            continue
        entity_idxs = [entity_to_idx[v] for v in cyc if v in entity_to_idx]
        for r in rels_on_cycle:
            r_idx = relation_to_idx.get(r)
            if r_idx is not None:
                pools[r_idx].update(entity_idxs)
    return {r_idx: sorted(ents) for r_idx, ents in pools.items()}


class HardNegativeDataset(torch.utils.data.Dataset):
    def __init__(self, train_set: np.ndarray, num_entities: int, num_relations: int,
                mode: str, neg_ratio: int, cycle_pools: dict | None = None,
                structural_frac: float = 0.7, label_smoothing_rate: float = 0.0,
                seed: int | None = None):
        assert mode in ("uniform", "self_only", "cycle_pool", "hybrid", "exclude_self")
        assert isinstance(train_set, np.ndarray)
        self.mode = mode
        self.neg_ratio = neg_ratio
        self.num_entities = num_entities
        self.cycle_pools = cycle_pools or {}
        self.structural_frac = structural_frac
        self.label_smoothing_rate = torch.tensor(label_smoothing_rate)
        self.rng = random.Random(seed)

        sorted_indices = np.lexsort((train_set[:, 2], train_set[:, 1], train_set[:, 0]))
        self.train_set = train_set[sorted_indices]
        self.length = len(self.train_set)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return torch.from_numpy(self.train_set[idx].copy()).long()

    def _pool_draw(self, r: int) -> int:
        pool = self.cycle_pools.get(r)
        if not pool:
            return self.rng.randrange(self.num_entities)
        return self.rng.choice(pool)

    def _uniform_excluding(self, excl: int) -> int:
        """Uniform over the num_entities-1 entities other than `excl`, exactly
        (not by-chance rejection) -- the isolating control for `self_only`:
        does coverage of everything EXCEPT the T3 self-candidate, at growing
        neg_ratio, recover TransE on its own, or was `uniform`'s own climb at
        high neg_ratio partly just its rising chance of drawing the
        self-candidate by accident (P = 1-((n-1)/n)^neg_ratio -> 63% at
        neg_ratio=990, n=1000 -- not negligible)?"""
        x = self.rng.randrange(self.num_entities - 1)
        return x + 1 if x >= excl else x

    def collate_fn(self, batch):
        batch = torch.stack(batch, dim=0)
        h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]
        rels = r.tolist()
        size_of_batch, _ = batch.shape
        label = torch.ones((size_of_batch,)) - self.label_smoothing_rate

        corrupt_head = bool(torch.rand(1) >= 0.5)   # one coin flip per batch,
        other = (t if corrupt_head else h).tolist()  # matches TriplePredictionDataset

        neg_label = torch.zeros(size_of_batch) + self.label_smoothing_rate
        corr_blocks = []
        for slot in range(self.neg_ratio):
            if self.mode == "uniform":
                block = [self.rng.randrange(self.num_entities) for _ in range(size_of_batch)]
            elif self.mode == "exclude_self":
                block = [self._uniform_excluding(o) for o in other]
            elif self.mode == "self_only":
                block = (other if slot == 0 else
                         [self.rng.randrange(self.num_entities) for _ in range(size_of_batch)])
            elif self.mode == "cycle_pool":
                block = [self._pool_draw(ri) for ri in rels]
            else:  # hybrid
                if slot == 0:
                    block = other
                elif self.rng.random() < self.structural_frac:
                    block = [self._pool_draw(ri) for ri in rels]
                else:
                    block = [self.rng.randrange(self.num_entities) for _ in range(size_of_batch)]
            corr_blocks.append(torch.tensor(block, dtype=torch.long))
        corr_entities = torch.cat(corr_blocks, dim=0)

        r_rep = r.repeat(self.neg_ratio)
        if corrupt_head:
            t_rep = t.repeat(self.neg_ratio)
            x = torch.cat((batch, torch.stack((corr_entities, r_rep, t_rep), dim=1)), dim=0)
        else:
            h_rep = h.repeat(self.neg_ratio)
            x = torch.cat((batch, torch.stack((h_rep, r_rep, corr_entities), dim=1)), dim=0)
        label = torch.cat((label, neg_label.repeat(self.neg_ratio)), dim=0)
        return x, label
