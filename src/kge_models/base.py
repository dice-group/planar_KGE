"""Shared plumbing under TransE, TransH, RotatE, DistMult, ComplEx, MuRE:
embedding-table construction, forward routing, dropout/normalization, and
optimizer construction.

Deliberately narrow -- things this project never needs are left
unimplemented rather than half-supported:
  - byte-pair-encoding (BytE) support. Nothing here trains a BytE model.
  - a Lightning-trainer base and its logging hooks -- the trainer is a
    plain Python epoch loop (exp_runner/trainer.py); nothing drives a
    Lightning `Trainer.fit()` over these models.
  - the Adopt/Muon optimizer branches -- unused by any config in this
    project. `configure_optimizers` raises a clear error if ever
    requested instead of silently doing something else.
"""
import logging
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)


class IdentityClass(torch.nn.Module):
    """No-op normalisation placeholder, used when --normalization is unset."""

    def __init__(self, args=None):
        super().__init__()
        self.args = args

    def __call__(self, x):
        return x

    @staticmethod
    def forward(x):
        return x


class BaseKGE(nn.Module):
    """Base class for all six KGE models in this package.

    Sub-classes must implement at minimum ``score`` (NegSample scoring) and,
    for KvsAll, ``forward_k_vs_all`` (either directly or via
    ``k_vs_all_score``).

    Parameters
    ----------
    args : dict
        Flat configuration dict. Required keys: ``embedding_dim``,
        ``num_entities``, ``num_relations``, ``learning_rate`` (or ``lr``),
        ``optim``, ``scoring_technique``.
    """

    def __init__(self, args: dict):
        super().__init__()
        self.args = args
        self.name = None
        self.embedding_dim = None
        self.num_entities = None
        self.num_relations = None
        self.learning_rate = None
        self.input_dropout_rate = None
        self.hidden_dropout_rate = None
        self.optimizer_name = None
        self.weight_decay = None
        self.loss = torch.nn.BCEWithLogitsLoss()
        self.selected_optimizer = None
        self.normalizer_class = None
        self.normalize_head_entity_embeddings = IdentityClass()
        self.normalize_relation_embeddings = IdentityClass()
        self.normalize_tail_entity_embeddings = IdentityClass()
        self.hidden_normalizer = IdentityClass()
        self.param_init = IdentityClass
        self.init_params_with_sanity_checking()

        self.input_dp_ent_real = torch.nn.Dropout(self.input_dropout_rate)
        self.input_dp_rel_real = torch.nn.Dropout(self.input_dropout_rate)
        self.hidden_dropout = torch.nn.Dropout(self.input_dropout_rate)

        self.entity_embeddings = torch.nn.Embedding(self.num_entities, self.embedding_dim)
        self.relation_embeddings = torch.nn.Embedding(self.num_relations, self.embedding_dim)
        self.param_init(self.entity_embeddings.weight.data)
        self.param_init(self.relation_embeddings.weight.data)

    def init_params_with_sanity_checking(self) -> None:
        self.weight_decay = self.args.get('weight_decay') or 0.0
        self.embedding_dim = self.args.get('embedding_dim') or 1
        self.num_entities = self.args.get('num_entities', None)
        self.num_relations = self.args.get('num_relations', None)
        self.learning_rate = self.args.get('learning_rate') or .1
        self.input_dropout_rate = self.args.get("input_dropout_rate") or 0.0
        self.hidden_dropout_rate = self.args.get("hidden_dropout_rate") or 0.0

        normalization = self.args.get("normalization")
        if normalization == 'LayerNorm':
            self.normalizer_class = torch.nn.LayerNorm
            self.normalize_head_entity_embeddings = self.normalizer_class(self.embedding_dim)
            self.normalize_relation_embeddings = self.normalizer_class(self.embedding_dim)
            if self.args['scoring_technique'] in ('NegSample', 'FixedNegSample', 'KvsSample', 'FSDP1vsSample'):
                self.normalize_tail_entity_embeddings = self.normalizer_class(self.embedding_dim)
        elif normalization == 'BatchNorm1d':
            self.normalizer_class = torch.nn.BatchNorm1d
            self.normalize_head_entity_embeddings = self.normalizer_class(self.embedding_dim, affine=False)
            self.normalize_relation_embeddings = self.normalizer_class(self.embedding_dim, affine=False)
            if self.args['scoring_technique'] in ('NegSample', 'FixedNegSample', 'KvsSample', 'FSDP1vsSample'):
                self.normalize_tail_entity_embeddings = self.normalizer_class(self.embedding_dim, affine=False)
        elif normalization is None:
            self.normalizer_class = IdentityClass
        else:
            raise NotImplementedError(f"normalization={normalization!r} not supported")

        self.optimizer_name = self.args.get('optim', None)

        init_param = self.args.get("init_param")
        if init_param is None:
            self.param_init = IdentityClass
        elif init_param == 'xavier_normal':
            self.param_init = torch.nn.init.xavier_normal_
        else:
            raise NotImplementedError(f"init_param={init_param!r} not supported")

    # -- forward routing: only NegSample (dim==3) and KvsAll (dim==2)
    # inputs are ever trained in this package ----------------------------
    def forward(self, x: torch.LongTensor) -> torch.FloatTensor:
        batch_size, dim = x.shape
        if dim == 3:
            return self.forward_triples(x)
        elif dim == 2:
            return self.forward_k_vs_all(x=x)
        raise ValueError(f"Cannot route forward() for input shape {tuple(x.shape)}")

    def forward_triples(self, x: torch.LongTensor) -> torch.Tensor:
        h_emb, r_emb, t_emb = self.get_triple_representation(x)
        return self.score(h_emb, r_emb, t_emb)

    def forward_k_vs_all(self, *args, **kwargs):
        raise ValueError(f'MODEL:{self.name} does not have forward_k_vs_all function')

    def get_triple_representation(self, idx_hrt) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        idx_head_entity, idx_relation, idx_tail_entity = idx_hrt[:, 0], idx_hrt[:, 1], idx_hrt[:, 2]
        head_ent_emb = self.normalize_head_entity_embeddings(
            self.input_dp_ent_real(self.entity_embeddings(idx_head_entity)))
        rel_ent_emb = self.normalize_relation_embeddings(self.input_dp_rel_real(self.relation_embeddings(idx_relation)))
        tail_ent_emb = self.normalize_tail_entity_embeddings(self.entity_embeddings(idx_tail_entity))
        return head_ent_emb, rel_ent_emb, tail_ent_emb

    def get_head_relation_representation(self, indexed_triple) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
        idx_head_entity, idx_relation = indexed_triple[:, 0], indexed_triple[:, 1]
        head_ent_emb = self.normalize_head_entity_embeddings(
            self.input_dp_ent_real(self.entity_embeddings(idx_head_entity)))
        rel_ent_emb = self.normalize_relation_embeddings(self.input_dp_rel_real(self.relation_embeddings(idx_relation)))
        return head_ent_emb, rel_ent_emb

    def get_embeddings(self):
        return (self.entity_embeddings.weight.data.detach(),
               self.relation_embeddings.weight.data.detach())

    # -- training / optimizer (Adam only; see module docstring for what's out of scope) --
    def training_step(self, batch, batch_idx=None) -> torch.FloatTensor:
        if len(batch) != 2:
            raise RuntimeError("Invalid batch received.")
        x_batch, y_batch = batch
        yhat_batch = self.forward(x_batch)
        return self.loss_function(yhat_batch, y_batch)

    def loss_function(self, yhat_batch: torch.FloatTensor, y_batch: torch.FloatTensor) -> torch.FloatTensor:
        return self.loss(yhat_batch, y_batch)

    def configure_optimizers(self, parameters=None):
        """Adam only -- the only optimizer any script in this package ever
        trains with."""
        if parameters is None:
            parameters = self.parameters()
        if self.optimizer_name != 'Adam':
            raise KeyError(f"optim={self.optimizer_name!r} is not supported by the "
                           "vendored engine (Adam only).")
        return torch.optim.Adam(parameters, lr=self.learning_rate, weight_decay=self.weight_decay)
