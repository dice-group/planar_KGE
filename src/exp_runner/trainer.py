"""One Trainer, two orthogonal axes: which model code runs (`engine`) and
which negative sampler draws for NegSample (`sampling`). One class handles
both the reserved-slot intervention and the plain baseline, since the
reserved-slot sampler (HardNegativeDataset) never depends on which model
code trains it -- no need for a separate epoch loop per sampler.

- **engine="local"** (default) -- the vendored port of dicee 0.3.3's 6 model
  classes (kge_models/), so nothing here depends on the dicee package for
  the numerically load-bearing parts (scoring, loss). See
  kge_models/base.py's module docstring for exactly what was ported.
- **engine="dicee"** -- the original passthrough path, kept as a
  cross-check: reuses dicee's own model/loss code directly, so a run
  matches a real `dicee` CLI run within seed/batch-order noise.

- **sampling="uniform"** (default) -- the field-standard negative sampler
  (replace head or tail with a uniformly drawn entity, the side picked by a
  fair coin), the paper's own baseline throughout Section 3.
- **sampling="self_only"** -- the paper's one intervention (Section
  sec:res-negsample): one of the fifty negative slots is reserved for the
  query's own opposite entity, the rest drawn uniformly. Composable with
  either engine.
Under `engine="dicee"`, sampling="uniform" uses dicee's own
`dataset_classes.construct_dataset` (preserving that engine's whole point --
exact dicee numerics); any other sampling value switches to
`hard_negative.HardNegativeDataset` even on the dicee engine. Under
`engine="local"`, HardNegativeDataset is used for every sampling value
including "uniform"
(a from-scratch, seed-independent reimplementation -- see
hard_negative.py's own docstring), which is why the two engines are not
expected to agree past ~2 decimal places even at matched hyperparameters
(see README.md's parity note).

`freeze_relation_scaling` is the one further ablation the paper actually
runs (sec:res-capacity's MuRE-with-S_r-pinned-to-ones arm) -- pins MuRE's
relation_embeddings table (its diagonal scaling) to ones and stops its
gradient, giving MuRE TransE's relation map exactly. Margin override,
entity-norm projection, zero'd entity bias, self-adversarial re-weighting
and structural negative pools are not implemented here, since new_v2.tex
never uses them -- the paper states plainly that "No embedding is
norm-constrained... no dropout or label smoothing is used," and
margin/self-adversarial/pool sampling don't appear in the text at all.

Output contract: model.pt, configuration.json, report.json,
entity_to_idx.csv, relation_to_idx.csv -- same shape either engine/sampler
combination, so evaluation/evaluator.py needs only one branch (on
configuration.json["engine"]) to load any run back.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any

# Scoring techniques trained with reciprocal triples enabled ((t, r_inverse,
# h) alongside every (h, r, t)) -- single source of truth for both this
# module and evaluation.evaluator.Evaluator's fast tail-only shortcut.
# HardNegativeDataset (any `sampling` other than plain dicee construct_dataset)
# never adds reciprocal triples, so this only matters when sampling=="uniform"
# and engine=="dicee".
RECIPROCAL_SCORING_TECHNIQUES = frozenset({"KvsAll"})

SAMPLING_MODES = frozenset({"uniform", "self_only", "exclude_self", "cycle_pool", "hybrid"})


@dataclass(frozen=True)
class ModelRoster:
    """Which model(s) to train and the shared hyper-parameters -- the
    paper's own setup (Section 3, `sec:setup`): lr=0.05, batch_size=512,
    50 uniform negatives per positive, no norm constraint, no weight decay,
    no dropout, no label smoothing. `dim=32`/`epochs=300`/`neg_ratio=50` is
    the base-cell config every table/figure not explicitly varying one of
    those uses.

    `extra` is an escape hatch for any other dicee Namespace field
    (weight_decay, input_dropout_rate, normalization, init_param,
    label_smoothing_rate, random_seed override, ...) -- unused by anything
    in this package's own scripts, kept because dicee's own arg-derivation
    (preprocesses_input_args) is still shared plumbing either engine goes
    through.
    """
    models: tuple[str, ...] = ("TransE", "DistMult", "RotatE")
    dim: int = 32
    epochs: int = 300
    neg_ratio: int = 50
    batch_size: int = 512
    lr: float = 0.05
    seed: int = 0
    scoring_technique: str = "NegSample"
    optim: str = "Adam"
    num_core: int = 2
    eval_every_n_epochs: int = 0
    eval_at_epochs: tuple[int, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)
    engine: str = "local"
    sampling: str = "uniform"
    freeze_relation_scaling: bool = False


class Trainer:
    """Trains one (cell, model) with a plain PyTorch epoch loop. No
    evaluation here -- evaluation/evaluator.py does the scoring."""

    def __init__(self, roster: ModelRoster):
        if roster.engine not in ("local", "dicee"):
            raise ValueError(f"engine must be 'local' or 'dicee', got {roster.engine!r}")
        if roster.sampling not in SAMPLING_MODES:
            raise ValueError(f"sampling must be one of {sorted(SAMPLING_MODES)}, got {roster.sampling!r}")
        self.roster = roster

    def run(self, source_path: str, run_dir: str, model_name: str,
           protocol: str = "realization") -> str:
        """source_path: a single triples file for realization, or a
        directory with train.txt/test.txt for generalization."""
        import lightning as pl
        from dicee.knowledge_graph import KG
        from dicee.static_funcs import read_or_load_kg
        from dicee.static_preprocess_funcs import preprocesses_input_args

        r = self.roster
        if protocol == "generalization" and r.sampling in ("cycle_pool", "hybrid"):
            raise ValueError(
                f"sampling={r.sampling!r} needs a cycle pool built from a single graph "
                "file; generalization supports uniform/self_only/exclude_self only")

        args = self._build_args(source_path, run_dir, model_name, protocol)
        os.makedirs(run_dir, exist_ok=True)
        args = preprocesses_input_args(args)
        pl.seed_everything(args.random_seed, workers=True)

        kg = read_or_load_kg(args, KG)
        args.num_entities = kg.num_entities
        args.num_relations = kg.num_relations

        model = self._build_model(args, model_name)
        loader = self._build_loader(args, kg, source_path, protocol)

        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        optimizer = model.configure_optimizers()
        if isinstance(optimizer, (tuple, list)):
            optimizer = optimizer[0]
        if isinstance(optimizer, dict):
            optimizer = optimizer["optimizer"]

        eval_epochs = self._eval_epochs(args.num_epochs)
        eval_splits = self._eval_splits(source_path, protocol) if eval_epochs else []
        n_epochs_eval_report: dict[int, dict] = {}

        from tqdm import tqdm
        epoch_bar = tqdm(range(1, args.num_epochs + 1),
                         desc=f"{model_name} ({protocol}, {r.engine}/{r.sampling})")
        for epoch in epoch_bar:
            model.train()
            total_loss, n_batches = 0.0, 0
            for batch in loader:
                batch = (tuple(b.to(device) for b in batch)
                         if isinstance(batch, (tuple, list)) else batch.to(device))
                loss = model.training_step(batch)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                total_loss += loss.item()
                n_batches += 1
            epoch_bar.set_postfix_str(f"loss={total_loss / n_batches:.4f}")
            if epoch in eval_epochs:
                n_epochs_eval_report[epoch] = self._periodic_eval(
                    model, kg, args.scoring_technique, eval_splits)
        model.eval()
        model.to("cpu")
        self._store(model, run_dir)
        self._write_outputs(run_dir, kg, vars(args) | {"engine": r.engine, "sampling": r.sampling},
                            n_epochs_eval_report)
        return run_dir

    # -- model / loader construction, branching only on engine -------------
    def _build_model(self, args, model_name: str):
        r = self.roster
        if r.engine == "dicee":
            from dicee.static_funcs import intialize_model
            model, _form = intialize_model(vars(args))
        else:
            from kge_models.models import initialize_model
            model = initialize_model(vars(args))

        if r.freeze_relation_scaling:
            import torch
            if not hasattr(model, "relation_embeddings"):
                raise ValueError(f"{model_name} has no relation_embeddings table to freeze")
            with torch.no_grad():
                model.relation_embeddings.weight.fill_(1.0)
            model.relation_embeddings.weight.requires_grad_(False)
        return model

    def _build_loader(self, args, kg, source_path: str, protocol: str):
        from torch.utils.data import DataLoader

        r = self.roster
        use_hard_negative = (args.scoring_technique == "NegSample"
                             and (r.sampling != "uniform" or r.engine == "local"))
        if use_hard_negative:
            # local engine always uses HardNegativeDataset (its own uniform
            # reimplementation included, see module docstring); the dicee
            # engine only switches to it for a non-uniform sampling mode.
            from exp_runner.hard_negative import HardNegativeDataset, build_relation_cycle_pools

            cycle_pools = None
            if r.sampling in ("cycle_pool", "hybrid"):
                entity_to_idx = self._idx_dict(kg.entity_to_idx)
                relation_to_idx = self._idx_dict(kg.relation_to_idx)
                graph_path = (source_path if protocol == "realization"
                             else os.path.join(source_path, "full_graph.txt"))
                cycle_pools = build_relation_cycle_pools(graph_path, entity_to_idx, relation_to_idx)
            train_set = HardNegativeDataset(
                train_set=kg.train_set, num_entities=kg.num_entities,
                num_relations=kg.num_relations, mode=r.sampling, neg_ratio=args.neg_ratio,
                cycle_pools=cycle_pools, label_smoothing_rate=args.label_smoothing_rate,
                seed=args.random_seed)
        else:
            from dicee.dataset_classes import construct_dataset
            train_set = construct_dataset(
                train_set=kg.train_set, entity_to_idx=kg.entity_to_idx,
                relation_to_idx=kg.relation_to_idx, form_of_labelling="EntityPrediction",
                scoring_technique=args.scoring_technique, neg_ratio=args.neg_ratio,
                label_smoothing_rate=args.label_smoothing_rate)
        return DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                          collate_fn=train_set.collate_fn)

    def _store(self, model, run_dir: str) -> None:
        if self.roster.engine == "dicee":
            from dicee.static_funcs import store
            store(trained_model=model, model_name="model", full_storage_path=run_dir)
        else:
            from kge_models.io import store
            store(model, run_dir)

    def _build_args(self, source_path: str, run_dir: str, model_name: str, protocol: str):
        from dicee.config import Namespace

        r = self.roster
        args = Namespace()
        args.model = model_name
        if protocol == "realization":
            args.path_single_kg = source_path
        elif protocol == "generalization":
            # dicee classifies split files by substring-matching the FULL
            # path for train/test/valid -- guard against those appearing in
            # a parent directory name.
            for token in ("train", "test", "valid"):
                if token in os.path.dirname(os.path.abspath(source_path)):
                    raise ValueError(
                        f"dataset path {source_path!r} contains '{token}' in a "
                        f"parent directory; dicee would misread it.")
            args.dataset_dir = source_path
        else:
            raise ValueError(f"unknown protocol {protocol!r}")

        args.scoring_technique = r.scoring_technique
        args.embedding_dim = r.dim
        args.batch_size = r.batch_size
        args.lr = r.lr
        args.random_seed = r.seed
        args.num_epochs = r.epochs
        args.neg_ratio = r.neg_ratio
        args.optim = r.optim
        args.num_core = r.num_core
        args.separator = "\t"
        reciprocal = (r.scoring_technique in RECIPROCAL_SCORING_TECHNIQUES and r.sampling == "uniform")
        args.eval_model = ("train_test" if protocol == "generalization"
                           else ("train" if reciprocal else None))
        for k, v in r.extra.items():
            setattr(args, k, v)
        args.full_storage_path = run_dir
        return args

    def _eval_epochs(self, num_epochs: int) -> set[int]:
        epochs = set(self.roster.eval_at_epochs)
        if self.roster.eval_every_n_epochs:
            epochs |= set(range(self.roster.eval_every_n_epochs, num_epochs + 1,
                               self.roster.eval_every_n_epochs))
        return epochs

    @staticmethod
    def _eval_splits(source_path: str, protocol: str) -> list[tuple[str, str, str]]:
        if protocol == "realization":
            candidates = [("Train", source_path, source_path)]
        else:
            graph_path = os.path.join(source_path, "full_graph.txt")
            candidates = [("Train", graph_path, os.path.join(source_path, "train.txt")),
                         ("Test", graph_path, os.path.join(source_path, "test.txt"))]
        return [(label, g, e) for label, g, e in candidates
               if os.path.exists(g) and os.path.exists(e)]

    @staticmethod
    def _idx_dict(mapping) -> dict:
        """kg.entity_to_idx/kg.relation_to_idx are a single-column
        pandas/polars DataFrame by default -- row position is the embedding
        index. Normalize to the name->idx dict callers expect; a plain dict
        passes through unchanged."""
        if isinstance(mapping, dict):
            return mapping
        cols = list(mapping.columns)
        name_col = cols[0] if cols[0] != "index" else cols[1]
        if "index" in cols:
            return dict(zip(mapping[name_col].to_list(), mapping["index"].to_list()))
        return dict(zip(mapping[name_col], mapping.index))

    @classmethod
    def _periodic_eval(cls, model, kg, scoring_technique: str,
                       eval_splits: list[tuple[str, str, str]]) -> dict:
        from evaluation.evaluator import Evaluator

        evaluator = Evaluator.from_model(model, cls._idx_dict(kg.entity_to_idx),
                                         cls._idx_dict(kg.relation_to_idx), scoring_technique)
        result = {}
        for label, graph_path, eval_path in eval_splits:
            metrics = evaluator.score(graph_path, eval_path)
            result[label] = {k: metrics[k] for k in ("H@1", "H@3", "H@10", "MRR")}
        model.train()
        return result

    @staticmethod
    def _write_outputs(run_dir, kg, config: dict, n_epochs_eval_report: dict) -> None:
        with open(os.path.join(run_dir, "configuration.json"), "w") as f:
            json.dump(config, f, indent=2)
        with open(os.path.join(run_dir, "report.json"), "w") as f:
            json.dump({"num_entities": kg.num_entities, "num_relations": kg.num_relations}, f)
        if n_epochs_eval_report:
            with open(os.path.join(run_dir, "n_epochs_eval_report.json"), "w") as f:
                json.dump({str(e): v for e, v in sorted(n_epochs_eval_report.items())}, f, indent=2)
