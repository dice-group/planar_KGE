"""Cycle-aware negative sampling: a drop-in NegSample replacement testing
whether closure-mitigation needs FULL candidate coverage (KvsAll/1vsAll,
O(|E|) per step) or just coverage of the specific candidates the
self-candidate mechanism implicates -- the query's own opposite entity (the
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
                 corrupting tail: the exact self-candidate); the rest
                 uniform. Cheapest possible test of the mechanism alone.
"""

import random

import numpy as np
import torch


class HardNegativeDataset(torch.utils.data.Dataset):
    def __init__(self, train_set: np.ndarray, num_entities: int, num_relations: int,
                mode: str, neg_ratio: int, label_smoothing_rate: float = 0.0,
                seed: int | None = None):
        assert mode in ("uniform", "self_only")
        assert isinstance(train_set, np.ndarray)
        self.mode = mode
        self.neg_ratio = neg_ratio
        self.num_entities = num_entities
        self.label_smoothing_rate = torch.tensor(label_smoothing_rate)
        self.rng = random.Random(seed)

        sorted_indices = np.lexsort((train_set[:, 2], train_set[:, 1], train_set[:, 0]))
        self.train_set = train_set[sorted_indices]
        self.length = len(self.train_set)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return torch.from_numpy(self.train_set[idx].copy()).long()

    def collate_fn(self, batch):
        batch = torch.stack(batch, dim=0)
        h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]
        size_of_batch, _ = batch.shape
        label = torch.ones((size_of_batch,)) - self.label_smoothing_rate

        corrupt_head = bool(torch.rand(1) >= 0.5)   # one coin flip per batch,
        other = (t if corrupt_head else h).tolist()  # matches TriplePredictionDataset

        neg_label = torch.zeros(size_of_batch) + self.label_smoothing_rate
        corr_blocks = []
        for slot in range(self.neg_ratio):
            if self.mode == "self_only" and slot == 0:
                block = other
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
