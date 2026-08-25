"""Vendored, trimmed port of dicee 0.3.3's models/base_model.py
(BaseKGELightning + BaseKGE) -- the shared plumbing under TransE, TransH,
RotatE, DistMult, ComplEx, MuRE.

Ported, not re-derived: this is the source of dicee's own forward-routing,
embedding-table init, dropout/normalization, and optimizer construction,
copied line-for-line so a matched (model, hyperparameters) run reproduces
dicee's numbers within seed noise -- see README.md's parity note.
The only trims relative to dicee's source are things this project never
uses:
  - byte-pair-encoding (BytE) support -- token_embeddings, the subword
    reduction Linear, forward_byte_pair_encoded_*, get_sentence_representation,
    get_bpe_head_and_relation_representation. Nothing in this project trains
    a BytE model.
  - the pl.LightningModule base and its logging hooks (self.log(...), the
    `_trainer` guard, on_train_epoch_end/*_dataloader stubs) -- the trainer
    here is a plain Python epoch loop (exp_runner/trainer.py), same as the
    dicee-passthrough engine this replaces; nothing drives a Lightning
    Trainer.fit() over these models.
  - the Adopt/Muon optimizer branches (dicee/models/adopt.py, ~1000 lines,
    unused anywhere in this project's configs). configure_optimizers
    raises a clear error if ever requested instead of silently doing
    something else.

Every other line -- embedding construction, get_triple_representation,
forward routing, training_step/loss_function -- is the same as dicee's.
"""
import logging
from typing import Dict, Tuple, Union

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
    """Base class for all vendored KGE models.

    Sub-classes must implement at minimum ``score`` (NegSample scoring) and,
    for KvsAll, ``forward_k_vs_all`` (either directly or via
    ``k_vs_all_score``, mirroring dicee's own two conventions).

    Parameters
    ----------
    args : dict
        Flat configuration dict (same shape as dicee's `vars(Namespace)`).
        Required keys: ``embedding_dim``, ``num_entities``, ``num_relations``,
        ``learning_rate`` (or ``lr``), ``optim``, ``scoring_technique``.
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

    # -- forward routing (dicee's own dispatch, BPE branches removed) -----
    def forward(self, x: Union[torch.LongTensor, Tuple[torch.LongTensor, torch.LongTensor]],
               y_idx: torch.LongTensor = None) -> torch.FloatTensor:
        if isinstance(x, tuple):
            x, y_idx = x
            return self.forward_k_vs_sample(x=x, target_entity_idx=y_idx)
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

    def forward_k_vs_sample(self, *args, **kwargs):
        raise ValueError(f'MODEL:{self.name} does not have forward_k_vs_sample function')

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

    # -- training / optimizer (dicee's own; Adopt/Muon out of scope, see module docstring) --
    def training_step(self, batch, batch_idx=None) -> torch.FloatTensor:
        if len(batch) == 2:
            x_batch, y_batch = batch
            yhat_batch = self.forward(x_batch)
        elif len(batch) == 3:
            x_batch, y_select, y_batch = batch
            yhat_batch = self.forward((x_batch, y_select))
        else:
            raise RuntimeError("Invalid batch received.")
        return self.loss_function(yhat_batch, y_batch)

    def loss_function(self, yhat_batch: torch.FloatTensor, y_batch: torch.FloatTensor) -> torch.FloatTensor:
        return self.loss(yhat_batch, y_batch)

    def configure_optimizers(self, parameters=None):
        if parameters is None:
            parameters = self.parameters()
        name = self.optimizer_name
        if name == 'SGD':
            return torch.optim.SGD(parameters, lr=self.learning_rate, momentum=0, dampening=0,
                                   weight_decay=self.weight_decay, nesterov=False)
        elif name == 'Adam':
            return torch.optim.Adam(parameters, lr=self.learning_rate, weight_decay=self.weight_decay)
        elif name == 'AdamW':
            return torch.optim.AdamW(parameters, lr=self.learning_rate, weight_decay=self.weight_decay)
        elif name == 'NAdam':
            return torch.optim.NAdam(parameters, lr=self.learning_rate, betas=(0.9, 0.999), eps=1e-08,
                                     weight_decay=self.weight_decay, momentum_decay=0.004)
        elif name == 'Adagrad':
            return torch.optim.Adagrad(parameters, lr=self.learning_rate, eps=1e-10,
                                       weight_decay=self.weight_decay)
        elif name == 'ASGD':
            return torch.optim.ASGD(parameters, lr=self.learning_rate, lambd=0.0001, alpha=0.75,
                                    weight_decay=self.weight_decay)
        raise KeyError(
            f"optim={name!r} is not supported by the vendored engine (SGD/Adam/AdamW/NAdam/"
            "Adagrad/ASGD only -- Adopt/Muon were deliberately not ported, see base.py's "
            "module docstring). Use --engine dicee if you need one of those.")
