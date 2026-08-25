"""Vendored port of dicee 0.3.3's models/real.py (DistMult, TransE, TransH,
MuRE) and models/complex.py (ComplEx, RotatE) -- the 6 models this project
compares. Scoring math is copied unchanged; see base.py's module docstring
for what parity this buys, and README.md for the matched-engine
verification.

The one deliberate departure from dicee: **margin is a constructor
argument**, not a hardcoded per-class default. dicee hardcodes TransE's
margin at 4 and RotatE's at 6.0 in __init__, and defines no margin
attribute at all on TransH/MuRE. Here all four distance-based models
(TransE/TransH/RotatE/MuRE) read `args.get('margin', <dicee's original
default>)` natively, applied inside every forward path (triples/k_vs_all/
k_vs_sample) uniformly -- so margin control now works under any scoring
technique, for all four models the same way, not just the two dicee happened
to expose. DistMult/ComplEx take no margin: their score is an unbounded
inner product with no ceiling to offset.
"""
import torch
from torch.nn import functional as F

from .base import BaseKGE

# dicee's own hardcoded per-model default, preserved as this port's default
# so an unset --margin reproduces the old engine's behaviour exactly.
_DICEE_DEFAULT_MARGIN = {"TransE": 4.0, "RotatE": 6.0, "TransH": 0.0, "MuRE": 0.0}


class DistMult(BaseKGE):
    """f(h, r, t) = sum_i h_i * r_i * t_i. Yang et al., ICLR 2015."""

    def __init__(self, args):
        super().__init__(args)
        self.name = 'DistMult'

    def k_vs_all_score(self, emb_h, emb_r, emb_E):
        return torch.mm(self.hidden_dropout(self.hidden_normalizer(emb_h * emb_r)), emb_E.transpose(1, 0))

    def forward_k_vs_all(self, x: torch.LongTensor) -> torch.FloatTensor:
        emb_head, emb_rel = self.get_head_relation_representation(x)
        return self.k_vs_all_score(emb_h=emb_head, emb_r=emb_rel, emb_E=self.entity_embeddings.weight)

    def forward_k_vs_sample(self, x: torch.LongTensor, target_entity_idx: torch.LongTensor) -> torch.FloatTensor:
        emb_head_real, emb_rel_real = self.get_head_relation_representation(x)
        hr = torch.einsum('bd, bd -> bd', emb_head_real, emb_rel_real)
        t = self.entity_embeddings(target_entity_idx)
        return torch.einsum('bd, bkd -> bk', hr, t)

    def score(self, h, r, t) -> torch.FloatTensor:
        return (self.hidden_dropout(self.hidden_normalizer(h * r)) * t).sum(dim=1)


class TransE(BaseKGE):
    """f(h, r, t) = margin - ||h + r - t||_2. Bordes et al., NeurIPS 2013."""

    def __init__(self, args):
        super().__init__(args)
        self.name = 'TransE'
        self._norm = 2
        self.margin = args.get('margin', _DICEE_DEFAULT_MARGIN["TransE"])

    def score(self, head_ent_emb, rel_ent_emb, tail_ent_emb) -> torch.FloatTensor:
        return self.margin - F.pairwise_distance(head_ent_emb + rel_ent_emb, tail_ent_emb, p=self._norm)

    def forward_k_vs_all(self, x: torch.Tensor) -> torch.FloatTensor:
        emb_head_real, emb_rel_real = self.get_head_relation_representation(x)
        distance = F.pairwise_distance(torch.unsqueeze(emb_head_real + emb_rel_real, 1),
                                       self.entity_embeddings.weight, p=self._norm)
        return self.margin - distance


class TransH(BaseKGE):
    """Relation-specific hyperplane projection then translation.
    f(h, r, t) = margin - ||h_r + r_d - t_r||_2^2. Wang et al., AAAI 2014."""

    def __init__(self, args):
        super().__init__(args)
        self.name = 'TransH'
        self.margin = args.get('margin', _DICEE_DEFAULT_MARGIN["TransH"])
        self.relation_normal_translations = torch.nn.Embedding(self.num_relations, self.embedding_dim)
        self.param_init(self.relation_normal_translations.weight.data)

    def forward_triples(self, x: torch.LongTensor) -> torch.FloatTensor:
        idx_relation = x[:, 1]
        head_ent_emb, rel_normal_emb, tail_ent_emb = self.get_triple_representation(x)
        rel_translation = self.relation_normal_translations(idx_relation)
        rel_normal = F.normalize(rel_normal_emb, p=2, dim=-1)
        head_proj = head_ent_emb - (rel_normal * head_ent_emb).sum(dim=1, keepdim=True) * rel_normal
        tail_proj = tail_ent_emb - (rel_normal * tail_ent_emb).sum(dim=1, keepdim=True) * rel_normal
        return self.margin - torch.sum((head_proj + rel_translation - tail_proj) ** 2, dim=1)

    def forward_k_vs_all(self, x: torch.LongTensor) -> torch.FloatTensor:
        idx_relation = x[:, 1]
        head_ent_emb, rel_normal_emb = self.get_head_relation_representation(x)
        rel_translation = self.relation_normal_translations(idx_relation)
        rel_normal = F.normalize(rel_normal_emb, p=2, dim=-1)

        head_proj = head_ent_emb - (rel_normal * head_ent_emb).sum(dim=1, keepdim=True) * rel_normal

        E = self.entity_embeddings.weight
        dot = rel_normal @ E.transpose(0, 1)
        tail_proj = E.unsqueeze(0) - dot.unsqueeze(-1) * rel_normal.unsqueeze(1)

        diff = (head_proj + rel_translation).unsqueeze(1) - tail_proj
        return self.margin - (diff ** 2).sum(dim=-1)

    def forward_k_vs_sample(self, x: torch.LongTensor, target_entity_idx: torch.LongTensor) -> torch.FloatTensor:
        idx_relation = x[:, 1]
        head_ent_emb, rel_normal_emb = self.get_head_relation_representation(x)
        rel_translation = self.relation_normal_translations(idx_relation)
        rel_normal = F.normalize(rel_normal_emb, p=2, dim=-1)

        head_proj = head_ent_emb - (rel_normal * head_ent_emb).sum(dim=1, keepdim=True) * rel_normal

        tail_ent_emb = self.entity_embeddings(target_entity_idx)
        dot = (rel_normal.unsqueeze(1) * tail_ent_emb).sum(dim=-1)
        tail_proj = tail_ent_emb - dot.unsqueeze(-1) * rel_normal.unsqueeze(1)

        diff = (head_proj + rel_translation).unsqueeze(1) - tail_proj
        return self.margin - (diff ** 2).sum(dim=-1)


class MuRE(BaseKGE):
    """f(h, r, t) = margin - ||R_r . h + t_r - t||_2 + b_h + b_t.
    Balazevic et al., NeurIPS 2019."""

    def __init__(self, args):
        super().__init__(args)
        self.name = 'MuRE'
        self.margin = args.get('margin', _DICEE_DEFAULT_MARGIN["MuRE"])
        self.relation_translations = torch.nn.Embedding(self.num_relations, self.embedding_dim)
        self.param_init(self.relation_translations.weight.data)
        self.b_h = torch.nn.Embedding(self.num_entities, 1)
        self.b_t = torch.nn.Embedding(self.num_entities, 1)
        self.param_init(self.b_h.weight.data)
        self.param_init(self.b_t.weight.data)

    def forward_triples(self, x: torch.LongTensor) -> torch.FloatTensor:
        idx_head_entity, idx_relation, idx_tail_entity = x[:, 0], x[:, 1], x[:, 2]
        head_ent_emb, rel_ent_emb, tail_ent_emb = self.get_triple_representation(x)
        rel_translation = self.relation_translations(idx_relation)
        distance = F.pairwise_distance(head_ent_emb * rel_ent_emb + rel_translation, tail_ent_emb, p=2)
        b_h = self.b_h(idx_head_entity).squeeze(1)
        b_t = self.b_t(idx_tail_entity).squeeze(1)
        return self.margin - distance + b_h + b_t

    def forward_k_vs_all(self, x: torch.LongTensor) -> torch.FloatTensor:
        idx_head_entity, idx_relation = x[:, 0], x[:, 1]
        emb_head_real, emb_rel_real = self.get_head_relation_representation(x)
        rel_translation = self.relation_translations(idx_relation)
        hr = emb_head_real * emb_rel_real + rel_translation
        distance = F.pairwise_distance(torch.unsqueeze(hr, 1), self.entity_embeddings.weight, p=2)
        b_h = self.b_h(idx_head_entity)
        b_t = self.b_t.weight.view(1, -1)
        return self.margin - distance + b_h + b_t

    def forward_k_vs_sample(self, x: torch.LongTensor, target_entity_idx: torch.LongTensor) -> torch.FloatTensor:
        idx_head_entity, idx_relation = x[:, 0], x[:, 1]
        emb_head_real, emb_rel_real = self.get_head_relation_representation(x)
        rel_translation = self.relation_translations(idx_relation)
        hr = emb_head_real * emb_rel_real + rel_translation
        emb_tail = self.entity_embeddings(target_entity_idx)
        distance = F.pairwise_distance(hr.unsqueeze(1), emb_tail, p=2)
        b_h = self.b_h(idx_head_entity)
        b_t = self.b_t(target_entity_idx).squeeze(-1)
        return self.margin - distance + b_h + b_t


class ComplEx(BaseKGE):
    """Hermitian inner product in complex space. Trouillon et al., ICML 2016."""

    def __init__(self, args):
        super().__init__(args)
        self.name = 'ComplEx'

    @staticmethod
    def score(head_ent_emb, rel_ent_emb, tail_ent_emb):
        emb_head_real, emb_head_imag = torch.hsplit(head_ent_emb, 2)
        emb_rel_real, emb_rel_imag = torch.hsplit(rel_ent_emb, 2)
        emb_tail_real, emb_tail_imag = torch.hsplit(tail_ent_emb, 2)
        real_real_real = (emb_head_real * emb_rel_real * emb_tail_real).sum(dim=1)
        real_imag_imag = (emb_head_real * emb_rel_imag * emb_tail_imag).sum(dim=1)
        imag_real_imag = (emb_head_imag * emb_rel_real * emb_tail_imag).sum(dim=1)
        imag_imag_real = (emb_head_imag * emb_rel_imag * emb_tail_real).sum(dim=1)
        return real_real_real + real_imag_imag + imag_real_imag - imag_imag_real

    @staticmethod
    def k_vs_all_score(emb_h, emb_r, emb_E):
        emb_head_real, emb_head_imag = torch.hsplit(emb_h, 2)
        emb_rel_real, emb_rel_imag = torch.hsplit(emb_r, 2)
        emb_tail_real, emb_tail_imag = torch.hsplit(emb_E, 2)
        emb_tail_real, emb_tail_imag = emb_tail_real.transpose(1, 0), emb_tail_imag.transpose(1, 0)
        real_real_real = torch.mm(emb_head_real * emb_rel_real, emb_tail_real)
        real_imag_imag = torch.mm(emb_head_real * emb_rel_imag, emb_tail_imag)
        imag_real_imag = torch.mm(emb_head_imag * emb_rel_real, emb_tail_imag)
        imag_imag_real = torch.mm(emb_head_imag * emb_rel_imag, emb_tail_real)
        return real_real_real + real_imag_imag + imag_real_imag - imag_imag_real

    def forward_k_vs_all(self, x: torch.LongTensor) -> torch.FloatTensor:
        head_ent_emb, rel_ent_emb = self.get_head_relation_representation(x)
        return self.k_vs_all_score(head_ent_emb, rel_ent_emb, self.entity_embeddings.weight)

    def forward_k_vs_sample(self, x: torch.LongTensor, target_entity_idx: torch.LongTensor):
        emb_h, emb_r = self.get_head_relation_representation(x)
        emb_T = self.entity_embeddings(target_entity_idx)
        emb_head_real, emb_head_imag = torch.hsplit(emb_h, 2)
        emb_rel_real, emb_rel_imag = torch.hsplit(emb_r, 2)
        emb_tail_real, emb_tail_imag = torch.split(emb_T, self.embedding_dim // 2, dim=-1)
        real_real_real = torch.einsum("bd, bkd -> bk", emb_head_real * emb_rel_real, emb_tail_real)
        real_imag_imag = torch.einsum("bd, bkd -> bk", emb_head_real * emb_rel_imag, emb_tail_imag)
        imag_real_imag = torch.einsum("bd, bkd -> bk", emb_head_imag * emb_rel_real, emb_tail_imag)
        imag_imag_real = torch.einsum("bd, bkd -> bk", emb_head_imag * emb_rel_imag, emb_tail_real)
        return real_real_real + real_imag_imag + imag_real_imag - imag_imag_real


class RotatE(BaseKGE):
    """Relational rotation in complex space.
    f(h, r, t) = margin - ||h . r - t||_2, |r_i| = 1. Sun et al., ICLR 2019."""

    def __init__(self, args):
        super().__init__(args)
        self.name = 'RotatE'
        self.margin = args.get('margin', _DICEE_DEFAULT_MARGIN["RotatE"])

        if self.embedding_dim % 2 != 0:
            raise ValueError(f"RotatE requires an even embedding_dim (got {self.embedding_dim}).")
        self.half_dim = self.embedding_dim // 2

        # Relations only need d/2 phase angles; rebuild the full-width table
        # BaseKGE.__init__ already created.
        self.relation_embeddings = torch.nn.Embedding(self.num_relations, self.half_dim)
        self.param_init(self.relation_embeddings.weight.data)

        normalizer = self.args.get("normalization")
        if normalizer == "LayerNorm":
            self.normalize_relation_embeddings = torch.nn.LayerNorm(self.half_dim)
        elif normalizer == "BatchNorm1d":
            self.normalize_relation_embeddings = torch.nn.BatchNorm1d(self.half_dim, affine=False)

    def _rotate(self, ent_emb: torch.FloatTensor, phase: torch.FloatTensor) -> torch.FloatTensor:
        ent_re, ent_im = ent_emb[:, :self.half_dim], ent_emb[:, self.half_dim:]
        rel_re, rel_im = torch.cos(phase), torch.sin(phase)
        rot_re = ent_re * rel_re - ent_im * rel_im
        rot_im = ent_re * rel_im + ent_im * rel_re
        return torch.cat((rot_re, rot_im), dim=1)

    def score(self, head_ent_emb, rel_ent_emb, tail_ent_emb) -> torch.FloatTensor:
        hr = self._rotate(head_ent_emb, rel_ent_emb)
        return self.margin - F.pairwise_distance(hr, tail_ent_emb, p=2)

    def forward_k_vs_all(self, x: torch.Tensor) -> torch.FloatTensor:
        emb_head_real, emb_rel_real = self.get_head_relation_representation(x)
        hr = self._rotate(emb_head_real, emb_rel_real)
        distance = F.pairwise_distance(torch.unsqueeze(hr, 1), self.entity_embeddings.weight, p=2)
        return self.margin - distance

    def forward_k_vs_sample(self, x: torch.Tensor, target_entity_idx: torch.Tensor) -> torch.FloatTensor:
        emb_head_real, emb_rel_real = self.get_head_relation_representation(x)
        hr = self._rotate(emb_head_real, emb_rel_real)
        emb_tail = self.entity_embeddings(target_entity_idx)
        distance = F.pairwise_distance(hr.unsqueeze(1), emb_tail, p=2)
        return self.margin - distance


REGISTRY = {
    "DistMult": DistMult, "TransE": TransE, "TransH": TransH,
    "MuRE": MuRE, "ComplEx": ComplEx, "RotatE": RotatE,
}


def initialize_model(args: dict):
    """Local equivalent of dicee.static_funcs.intialize_model, keyed to this
    module's REGISTRY instead of dicee's own. Returns the model instance
    only (dicee's version also returns a `form_of_labelling` string derived
    from scoring_technique; callers here already have that from
    args['scoring_technique'] directly, so it isn't duplicated)."""
    name = args['model']
    cls = REGISTRY.get(name)
    if cls is None:
        raise KeyError(f"model={name!r} not in the vendored registry {sorted(REGISTRY)}; "
                       "use --engine dicee for any other dicee model")
    return cls(args)
