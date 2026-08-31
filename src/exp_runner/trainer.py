"""Trains one (cell, model) through dicee.

Standard runs are handed to dicee's own `Execute` pipeline unchanged, so
model code, loss, negative sampling and checkpoint format are dicee's. Two
interventions have no dicee equivalent and keep a local epoch loop over
dicee's own model classes:

- **sampling="self_only"** -- one of the negative slots is reserved for the
  query's own opposite entity, the rest drawn uniformly, via
  `hard_negative.HardNegativeDataset`. The default, `sampling="uniform"`
  (replace head or tail with a uniformly drawn entity, side picked by a
  fair coin), is the field-standard sampler and goes through dicee.
- **freeze_relation_scaling** -- pins MuRE's relation_embeddings table (its
  diagonal scaling) to ones and stops its gradient, giving MuRE TransE's
  relation map exactly.

KvsAll has no reserved-slot intervention to make (full candidate coverage),
so it always goes through dicee.

`margin` reaches TransE/TransH/RotatE as dicee's own `margin` argument,
resolved per model through DEFAULT_MARGINS unless a run overrides it.
MuRE does not read it: its score is `-||.||_2 + b_h + b_t`, with no margin
term, so the value is inert for that model.

`device` selects the hardware dicee trains on: "gpu" runs dicee's
Lightning trainer (`trainer="PL"`, accelerator auto), "cpu" its
`torchCPUTrainer`, "auto" the former when CUDA is available. The choice is
hardware only -- CPU and GPU runs of the same config agree on Hits@1 and
MRR, differing at most in the fourth decimal of Hits@3/@10 where a single
tied rank falls the other way.

No embedding is norm-constrained, and no dropout or label smoothing is
used. Entity-norm projection, zero'd entity bias, self-adversarial
re-weighting and structural negative pools are not implemented.

Output contract (both paths): model.pt, configuration.json, report.json,
entity_to_idx.csv, relation_to_idx.csv -- evaluation/evaluator.py loads any
run back via dicee.static_funcs.load_model.
"""

import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Any

# Scoring techniques trained with reciprocal triples enabled ((t, r_inverse,
# h) alongside every (h, r, t)) -- single source of truth for both this
# module and evaluation.evaluator.Evaluator's fast tail-only shortcut.
# HardNegativeDataset (every self_only run) never adds reciprocal triples.
RECIPROCAL_SCORING_TECHNIQUES = frozenset({"KvsAll"})

SAMPLING_MODES = frozenset({"uniform", "self_only"})

DEVICE_MODES = frozenset({"auto", "cpu", "gpu"})

# Each distance-based model carries its own margin in its score function,
# and dicee's per-model fallbacks (`args.get("margin", <default>)`) never
# fire: a run driven from a config always supplies `margin`, so a single
# value set there silently replaces all of them at once. Collapsing them to
# one scalar moves RotatE a long way -- Flip-triangulation realization
# Hits@1 is 0.89 at 6.0 against 0.75 at 4.0 -- so resolve the margin per
# model instead. MuRE, DistMult and ComplEx have no margin term in their
# score and ignore the value entirely.
DEFAULT_MARGINS = {"TransE": 4.0, "TransH": 4.0, "RotatE": 6.0, "Pyke": 1.0}


def margin_for(model_name: str, override: float | None) -> float:
    """The margin a run of `model_name` trains at."""
    if override is not None:
        return override
    return DEFAULT_MARGINS.get(model_name, 0.0)


def use_cuda(device: str) -> bool:
    """Whether a run asking for `device` should train on the GPU."""
    if device == "cpu":
        return False
    import torch

    if torch.cuda.is_available():
        return True
    if device == "gpu":
        raise RuntimeError("device='gpu' but torch.cuda.is_available() is False")
    return False


@dataclass(frozen=True)
class ModelRoster:
    """Which model(s) to train and the shared hyper-parameters:
    lr=0.05, batch_size=512, 50 uniform negatives per positive, no norm
    constraint, no weight decay, no dropout, no label smoothing.
    `dim=32`/`epochs=300`/`neg_ratio=50` is the base-cell config.

    `margin` of None gives each model its own DEFAULT_MARGINS value; a
    number overrides all of them. It reaches the score functions of
    TransE/TransH/RotatE and is inert for MuRE, DistMult and ComplEx.

    `device` is "auto" (GPU when one is visible), "gpu" or "cpu"; it
    changes only which hardware trains the run, not the run's config.

    `extra` is an escape hatch for any other dicee Namespace field
    (weight_decay, input_dropout_rate, normalization, init_param, ...),
    applied last and so able to override any field set here. `optim` is
    fixed to "Adam".
    """
    models: tuple[str, ...] = ("TransE", "DistMult", "RotatE")
    dim: int = 32
    epochs: int = 300
    neg_ratio: int = 50
    batch_size: int = 512
    lr: float = 0.05
    seed: int = 0
    margin: float | None = None
    scoring_technique: str = "NegSample"
    optim: str = "Adam"
    num_core: int = 2
    device: str = "auto"
    eval_every_n_epochs: int = 0
    eval_at_epochs: tuple[int, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)
    sampling: str = "uniform"
    freeze_relation_scaling: bool = False


class Trainer:
    """Trains one (cell, model). No evaluation here -- evaluation/
    evaluator.py does the scoring."""

    def __init__(self, roster: ModelRoster):
        if roster.sampling not in SAMPLING_MODES:
            raise ValueError(f"sampling must be one of {sorted(SAMPLING_MODES)}, got {roster.sampling!r}")
        if roster.device not in DEVICE_MODES:
            raise ValueError(f"device must be one of {sorted(DEVICE_MODES)}, got {roster.device!r}")
        self.roster = roster

    @property
    def _is_intervention(self) -> bool:
        """True when this run needs the local loop: dicee has no reserved-
        slot negative sampler and no way to freeze a relation table."""
        r = self.roster
        return r.sampling != "uniform" or r.freeze_relation_scaling

    def run(self, source_path: str, run_dir: str, model_name: str,
            protocol: str = "realization") -> str:
        """source_path: a single triples file for realization, or a
        directory with train.txt/test.txt for generalization."""
        self._cap_cpu_threads()
        args = self._build_args(source_path, run_dir, model_name, protocol)
        if self._is_intervention:
            return self._run_local(args, run_dir, model_name)
        return self._run_dicee(args, run_dir)

    def _cap_cpu_threads(self) -> None:
        """Hold a CPU run to `num_core` compute threads.

        These graphs are small enough that a run left to grab every core
        spends most of its time in thread synchronization: the base cell
        takes 116 s across 24 threads and 25 s across 2. Capping also makes
        `num_core` the whole CPU budget of a run, so several can be queued
        against one machine without oversubscribing it.
        """
        if use_cuda(self.roster.device):
            return
        # A CPU run still builds a CUDA context whenever a device is
        # visible -- ~450 MB of a shared GPU held by a process that never
        # computes on it, and an outright failure when that GPU is full,
        # because the optimizer step probes the accelerator whatever
        # device its tensors are on. Hide the device instead.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch

        torch.set_num_threads(max(1, self.roster.num_core))

    # -- dicee path ----------------------------------------------------------
    def _run_dicee(self, args, run_dir: str) -> str:
        from dicee.executer import Execute

        run_dir = os.path.abspath(run_dir)
        os.makedirs(run_dir, exist_ok=True)
        args.path_to_store_single_run = run_dir
        args.full_storage_path = run_dir
        # Lightning's default checkpoint callback writes <cwd>/checkpoints/
        # under a name fixed by epoch and step, so runs sharing a working
        # directory overwrite each other's temp file mid-save and one of
        # them dies. dicee forwards no way to redirect it, so give every
        # run a scratch working directory of its own -- not run_dir, which
        # Execute itself recreates. Every path reaching dicee is absolute
        # by now, and the checkpoints written there are Lightning's own
        # epoch snapshots, not the model.pt this package keeps.
        cwd = os.getcwd()
        scratch = tempfile.mkdtemp(prefix="dicee_run_")
        os.chdir(scratch)
        try:
            Execute(args).start()
        finally:
            os.chdir(cwd)
            shutil.rmtree(scratch, ignore_errors=True)
        # dicee keys its own eval_report.json by split ({"Train": {...}});
        # evaluation/evaluator.py writes this package's flat, by_role-
        # bearing report to that same name. Move dicee's aside so the two
        # never collide and readers can't pick up the wrong shape.
        produced = os.path.join(run_dir, "eval_report.json")
        if os.path.exists(produced):
            os.replace(produced, os.path.join(run_dir, "dicee_eval_report.json"))
        return run_dir

    # -- local path (the two interventions) ----------------------------------
    def _run_local(self, args, run_dir: str, model_name: str) -> str:
        import lightning as pl
        import torch
        from tqdm import tqdm
        from dicee.knowledge_graph import KG
        from dicee.static_funcs import read_or_load_kg
        from dicee.static_preprocess_funcs import preprocesses_input_args

        r = self.roster
        os.makedirs(run_dir, exist_ok=True)
        args = preprocesses_input_args(args)
        pl.seed_everything(args.random_seed, workers=True)

        kg = read_or_load_kg(args, KG)
        args.num_entities = kg.num_entities
        args.num_relations = kg.num_relations

        model = self._build_model(args)
        loader = self._build_loader(args, kg)

        device = torch.device("cuda" if use_cuda(r.device) else "cpu")
        model.to(device)
        optimizer = model.configure_optimizers()
        if isinstance(optimizer, (tuple, list)):
            optimizer = optimizer[0]
        if isinstance(optimizer, dict):
            optimizer = optimizer["optimizer"]

        epoch_bar = tqdm(range(1, args.num_epochs + 1),
                         desc=f"{model_name} ({r.sampling})")
        for _ in epoch_bar:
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

        model.eval()
        model.to("cpu")
        torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
        self._write_outputs(run_dir, kg, vars(args) | {"sampling": r.sampling})
        return run_dir

    def _build_model(self, args):
        from dicee.static_funcs import intialize_model

        model, _ = intialize_model(vars(args))
        if self.roster.freeze_relation_scaling:
            import torch
            if not hasattr(model, "relation_embeddings"):
                raise ValueError(f"{args.model} has no relation_embeddings table to freeze")
            with torch.no_grad():
                model.relation_embeddings.weight.fill_(1.0)
            model.relation_embeddings.weight.requires_grad_(False)
        return model

    def _build_loader(self, args, kg):
        from torch.utils.data import DataLoader

        if args.scoring_technique == "NegSample":
            from exp_runner.hard_negative import HardNegativeDataset

            train_set = HardNegativeDataset(
                train_set=kg.train_set, num_entities=kg.num_entities,
                num_relations=kg.num_relations, mode=self.roster.sampling,
                neg_ratio=args.neg_ratio,
                label_smoothing_rate=args.label_smoothing_rate,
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

    @staticmethod
    def _write_outputs(run_dir: str, kg, config: dict) -> None:
        with open(os.path.join(run_dir, "configuration.json"), "w") as f:
            json.dump(config, f, indent=2, default=str)
        with open(os.path.join(run_dir, "report.json"), "w") as f:
            json.dump({"num_entities": kg.num_entities,
                       "num_relations": kg.num_relations}, f)

    # -- shared argument construction ----------------------------------------
    def _build_args(self, source_path: str, run_dir: str, model_name: str, protocol: str):
        from dicee.config import Namespace

        r = self.roster
        args = Namespace()
        args.model = model_name
        source_path = os.path.abspath(source_path)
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
        args.margin = margin_for(model_name, r.margin)
        args.optim = r.optim
        args.num_core = r.num_core
        # dicee's default trainer is CPU-only whatever hardware is present;
        # its Lightning trainer is the one that picks up a visible GPU.
        args.trainer = "PL" if use_cuda(r.device) else "torchCPUTrainer"
        args.separator = "\t"
        args.eval_every_n_epochs = r.eval_every_n_epochs
        args.eval_at_epochs = list(r.eval_at_epochs)
        reciprocal = (r.scoring_technique in RECIPROCAL_SCORING_TECHNIQUES and r.sampling == "uniform")
        args.eval_model = ("train_test" if protocol == "generalization"
                           else ("train" if reciprocal else None))
        for k, v in r.extra.items():
            setattr(args, k, v)
        args.full_storage_path = os.path.abspath(run_dir)
        return args
