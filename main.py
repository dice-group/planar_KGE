#!/usr/bin/env python3
"""Planar knowledge graph generation, training and evaluation.

Three parts, one entry point:
  patternkg   generates synthetic planar KGs (KGs/synthetic_planar/<cell>/)
  exp_runner  trains embedding models on a cell (Experiments/<run>/)
  evaluation  loads the trained model and computes MRR/H@k

Usage:
  .venv/bin/python main.py list
  .venv/bin/python main.py generate --cells tree,grid,...
                                              [--n_nodes 1000] [--gen_seed 0]
  .venv/bin/python main.py train    --dataset_dir DIR
                                              [--models TransE,DistMult,RotatE]
                                              [--protocol realization|generalization|both]
                                              [--embedding_dim 32] [--num_epochs 300]
                                              [--margin 4] [--sampling uniform|self_only]
                                              [--device auto|cpu|gpu] [--num_core 2]
  .venv/bin/python main.py evaluate    [same selectors as train, minus --eval_model]
  .venv/bin/python main.py run         [same selectors as train]   # train+evaluate
  .venv/bin/python main.py queue    --file JOBS --jobs N [--log_dir DIR]

`generate` is the only subcommand tied to the synthetic cell families
(--cells/--n_nodes/--gen_seed). Every other subcommand (train/evaluate/run)
takes any KG at --dataset_dir DIR -- one of this package's own generated
cells (KGs/synthetic_planar/<cell>/) or an arbitrary external directory.
Resolved per --protocol:
  realization    -- DIR/full_graph.txt is the whole graph, trained and
                     evaluated on itself -> Train MRR (representability).
  generalization -- DIR/train.txt trains, DIR/test.txt is held out
                     -> Test MRR.

Each trained (protocol, model) combo is written to its own directory
(resolve_run_dirs): --experiment_dir DIR given -> that literal path;
omitted -> a fresh Experiments/<timestamp> directory per combo.

Training runs through dicee: a standard run is handed to dicee's own
Execute pipeline, so models, loss and checkpoint format are dicee's. The
two interventions below have no dicee equivalent and use a local epoch
loop over dicee's model classes instead.
--sampling uniform (default) is the baseline negative sampler;
--sampling self_only is the one intervention on it: one of the negative
slots is reserved for the query's own opposite entity.
--freeze_relation_scaling is the MuRE ablation that pins MuRE's relation
scaling to ones, giving it TransE's relation map exactly.

See exp_runner/trainer.py's module docstring for the full design rationale.
"""

import argparse
import json
import os
import sys
from dataclasses import fields as dc_fields
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from patternkg import suite                        # noqa: E402
from patternkg.pipeline import generate_dataset    # noqa: E402
from patternkg.dials import DIALS                  # noqa: E402
from exp_runner.dispatch import read_jobs, run_jobs  # noqa: E402
from exp_runner.trainer import DEFAULT_MARGINS, ModelRoster, Trainer  # noqa: E402
from exp_runner.sweeps import SWEEPS                # noqa: E402
from evaluation.evaluator import Evaluator         # noqa: E402

KGS_ROOT = ROOT / "KGs" / "synthetic_planar"
EXPERIMENTS_ROOT = ROOT / "Experiments"

# Below this, a cell's test set isn't a real statistic -- notably the tree
# control (beta=0), where nearly every edge is a bridge and the
# connectivity-preserving split has almost nothing left to hold out.
MIN_TEST_TRIPLES = 3

ROSTER_DEFAULTS = {f.name: f.default for f in dc_fields(ModelRoster)}


def dataset_paths(dataset_dir: str, protocol: str) -> tuple[str, str, str | None]:
    """(train_arg, graph_path, eval_path) for a --dataset_dir + --protocol."""
    graph_path = os.path.join(dataset_dir, "full_graph.txt")
    if protocol == "realization":
        return graph_path, graph_path, None
    return dataset_dir, graph_path, os.path.join(dataset_dir, "test.txt")


def resolve_run_dirs(protocols: list[str], models: list[str],
                     experiment_dir: str | None) -> dict[tuple[str, str], Path]:
    combos = [(p, m) for p in protocols for m in models]
    if experiment_dir:
        if len(combos) == 1:
            return {combos[0]: Path(experiment_dir)}
        # multiple (protocol, model) combos can't share one literal
        # directory -- each Trainer.run() writes an unqualified model.pt/
        # eval_report.json, so a shared dir means every model after the
        # first sees model.pt already present and is silently skipped and
        # evaluated against the PREVIOUS model's checkpoint. Disambiguate.
        return {(p, m): Path(f"{experiment_dir}_{p}_{m}" if len(protocols) > 1
                             else f"{experiment_dir}_{m}")
               for p, m in combos}
    return {(p, m): EXPERIMENTS_ROOT / datetime.now().strftime("%Y-%m-%d %H-%M-%S.%f")
           for p, m in combos}


def resolve_cells(names: str | None, n_nodes: int, gen_seed: int) -> list[suite.Cell]:
    picked = names.split(",") if names else suite.cell_names()
    return [suite.cell(n.strip(), n_nodes=n_nodes, gen_seed=gen_seed) for n in picked]


def resolve_protocols(protocol: str) -> list[str]:
    return ["realization", "generalization"] if protocol == "both" else [protocol]


def resolve_roster(args) -> ModelRoster:
    models = args.models.split(",")
    eval_at_epochs = tuple(int(e) for e in args.eval_at_epochs.split(",") if e.strip())
    return ModelRoster(models=tuple(models), dim=args.embedding_dim, epochs=args.num_epochs,
                       neg_ratio=args.neg_ratio, batch_size=args.batch_size,
                       lr=args.lr, seed=args.seed, margin=args.margin,
                       scoring_technique=args.scoring_technique, num_core=args.num_core,
                       device=args.device,
                       eval_every_n_epochs=args.eval_every_n_epochs, eval_at_epochs=eval_at_epochs,
                       extra=args.dicee_args, sampling=args.sampling,
                       freeze_relation_scaling=args.freeze_relation_scaling,
                       freeze_transh_normal=args.freeze_transh_normal,
                       zero_entity_bias=args.zero_entity_bias,
                       tie_entity_bias=args.tie_entity_bias)


def print_roster(roster: ModelRoster) -> None:
    print(f"[defaults] sampling={roster.sampling} "
         f"scoring_technique={roster.scoring_technique} "
         f"embedding_dim={roster.dim} num_epochs={roster.epochs} lr={roster.lr} "
         f"batch_size={roster.batch_size} neg_ratio={roster.neg_ratio} "
         + (f"margin={roster.margin} " if roster.margin is not None
            else "margin=per-model ")
         + f"seed={roster.seed} num_core={roster.num_core} device={roster.device}"
         + (" freeze_relation_scaling" if roster.freeze_relation_scaling else "")
         + (f" eval_every_n_epochs={roster.eval_every_n_epochs}" if roster.eval_every_n_epochs else "")
         + (f" eval_at_epochs={list(roster.eval_at_epochs)}" if roster.eval_at_epochs else "")
         + (f" extra={roster.extra}" if roster.extra else ""))


def resolve_eval_model(eval_model: str | None, protocol: str) -> str | None:
    if eval_model is None:
        return "train" if protocol == "realization" else "train_test"
    if eval_model == "None":
        return None
    return eval_model


def log_eval(dataset_dir: str, name: str, model: str, protocol: str,
            eval_model: str | None, run_out: Path) -> None:
    eval_model = resolve_eval_model(eval_model, protocol)
    if eval_model is None:
        return
    _, graph_path, _ = dataset_paths(dataset_dir, protocol)
    if not os.path.exists(graph_path):
        return
    splits = []
    if "train" in eval_model:
        splits.append(("Train", graph_path if protocol == "realization"
                       else os.path.join(dataset_dir, "train.txt")))
    if "test" in eval_model and protocol == "generalization":
        splits.append(("Test", os.path.join(dataset_dir, "test.txt")))
    splits = [(label, path) for label, path in splits if os.path.exists(path)]
    if not splits:
        return
    evaluator = Evaluator(str(run_out))
    print(f"Dataset {name} Protocol {protocol}:")
    for split_label, eval_path in splits:
        metrics = evaluator.score(graph_path, eval_path)
        print(f"Evaluate {model} on {split_label} set")
        print({k: metrics[k] for k in ("H@1", "H@3", "H@10", "MRR")})


# --------------------------------------------------------------------------- #
def cmd_list(_args):
    for name in suite.cell_names():
        print(name)


def cmd_dial(args):
    if not args.name:
        for name in sorted(DIALS):
            print(name)
        return
    dial_cls = DIALS.get(args.name)
    if dial_cls is None:
        sys.exit(f"unknown dial {args.name!r}; run `main.py dial` to list them")
    dial_cls().run(**args.params)


def cmd_sweep(args):
    if not args.name:
        for name in sorted(SWEEPS):
            print(name)
        return
    sweep_cls = SWEEPS.get(args.name)
    if sweep_cls is None:
        sys.exit(f"unknown sweep {args.name!r}; run `main.py sweep` to list them")
    sweep_cls().run(**args.params)


def cmd_generate(args):
    cells = resolve_cells(args.cells, args.n_nodes, args.gen_seed)
    for c in cells:
        out = KGS_ROOT / c.dir_name
        if os.path.exists(out / "manifest.json") and not args.force:
            print(f"{c.name}: already generated -> {out} (--force to regenerate)")
            continue
        manifest = generate_dataset(
            c.family(), c.knobs(), c.signature(),
            topo_seed=c.gen_seed, label_seed=c.gen_seed,
            outdir=str(out), cf_target=args.cf_target, test_frac=args.test_frac)
        print(f"{c.name}: generated -> {out} "
              f"(beta={manifest['topology']['beta']}, "
              f"R_used={manifest['realized']['R_used']}, "
              f"n_train={manifest['splits']['n_train']}, "
              f"n_test={manifest['splits']['n_test']} "
              f"[{manifest['splits']['n_test_entailed']} entailed], "
              f"by_role={manifest['splits']['test_by_role']})")


def _train_one(dataset_dir: str, model: str, roster: ModelRoster, protocol: str,
               out: Path, force: bool, eval_model: str | None = None):
    name = os.path.basename(os.path.normpath(dataset_dir))
    train_arg, graph_path, eval_path = dataset_paths(dataset_dir, protocol)
    exists = (os.path.exists(train_arg) if protocol == "realization"
             else os.path.exists(os.path.join(train_arg, "train.txt")))
    if not exists:
        print(f"{name}/{model}/{protocol}: no dataset at {train_arg}; "
              "check --dataset_dir (or run `generate` first for a cell)")
        return None
    if protocol == "generalization":
        n_test = sum(1 for _ in open(eval_path)) if os.path.exists(eval_path) else 0
        if n_test < MIN_TEST_TRIPLES:
            print(f"{name}/{model}/{protocol}: skipped -- n_test={n_test} < "
                  f"MIN_TEST_TRIPLES={MIN_TEST_TRIPLES} (not a real statistic)")
            return None
    if os.path.exists(out / "model.pt") and not force:
        print(f"{name}/{model}/{protocol}: already trained -> {out}")
    else:
        print(f"{name}/{model}/{protocol}: training -> {out}")
        Trainer(roster).run(train_arg, str(out), model, protocol)
    log_eval(dataset_dir, name, model, protocol, eval_model, out)
    return out


def cmd_train(args):
    roster = resolve_roster(args)
    models = args.models.split(",")
    protocols = resolve_protocols(args.protocol)
    print_roster(roster)
    run_dirs = resolve_run_dirs(protocols, models, args.experiment_dir)
    for protocol in protocols:
        for model in models:
            _train_one(args.dataset_dir, model, roster, protocol, run_dirs[(protocol, model)],
                      args.force, args.eval_model)


def _evaluate_one(dataset_dir: str, model: str, protocol: str, out: Path, force: bool,
                  has_experiment_dir: bool):
    name = os.path.basename(os.path.normpath(dataset_dir))
    if not os.path.exists(out / "model.pt"):
        hint = ("; run `train` first" if has_experiment_dir else
               "; run `train` first, or pass the --experiment_dir it printed")
        print(f"{name}/{model}/{protocol}: no trained model at {out}{hint}")
        return None
    if os.path.exists(out / "eval_report.json") and not force:
        with open(out / "eval_report.json") as f:
            report = json.load(f)
        print(f"{name}/{model}/{protocol}: MRR={report.get('MRR'):.4f} (cached -> {out})")
        return report
    _, graph_path, eval_path = dataset_paths(dataset_dir, protocol)
    if not os.path.exists(graph_path):
        print(f"{name}/{model}/{protocol}: no full_graph.txt at {graph_path}; "
              "evaluate needs one for the filtered-ranking vocab")
        return None
    report = Evaluator(str(out)).evaluate(graph_path, protocol, eval_path)
    print(f"{name}/{model}/{protocol}: MRR={report.get('MRR'):.4f} -> {out}")
    return report


def merge_report(name: str, results: dict[tuple[str, str], dict]) -> Path:
    """Merge this invocation's metrics into the shared Experiments/report.json.

    Every run also writes its own eval_report.json; this file is the rolling
    index across runs. Queued runs write it concurrently, so the whole
    read-modify-write is held under an exclusive lock on the file itself.
    """
    import fcntl

    os.makedirs(EXPERIMENTS_ROOT, exist_ok=True)
    out = EXPERIMENTS_ROOT / "report.json"
    with open(out, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            text = f.read()
            report = json.loads(text) if text.strip() else {}
            for (protocol, model), r in results.items():
                report.setdefault(protocol, {}).setdefault(name, {})[model] = r
            f.seek(0)
            f.truncate()
            json.dump(report, f, indent=2)
            # flush inside the lock: Python buffers the write, and a close
            # that happens after the unlock lets a concurrent reader see a
            # half-written file.
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return out


def cmd_evaluate(args, run_dirs: dict[tuple[str, str], Path] | None = None):
    models = args.models.split(",")
    protocols = resolve_protocols(args.protocol)
    if run_dirs is None:
        run_dirs = resolve_run_dirs(protocols, models, args.experiment_dir)
    name = os.path.basename(os.path.normpath(args.dataset_dir))
    results = {}
    for protocol in protocols:
        for model in models:
            r = _evaluate_one(args.dataset_dir, model, protocol, run_dirs[(protocol, model)],
                             args.force, bool(args.experiment_dir))
            if r is not None:
                results[(protocol, model)] = r
    if results:
        print(f"report -> {merge_report(name, results)}")


def cmd_run(args):
    roster = resolve_roster(args)
    models = args.models.split(",")
    protocols = resolve_protocols(args.protocol)
    print_roster(roster)
    run_dirs = resolve_run_dirs(protocols, models, args.experiment_dir)
    for protocol in protocols:
        for model in models:
            _train_one(args.dataset_dir, model, roster, protocol, run_dirs[(protocol, model)],
                      args.force, args.eval_model)
    cmd_evaluate(args, run_dirs)


def cmd_queue(args):
    n_failed = run_jobs(read_jobs(args.file), concurrency=args.jobs,
                        log_dir=args.log_dir, keep_going=not args.stop_on_error)
    if n_failed:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)

    p_list = sub.add_parser("list", help="list default cell names")
    p_list.set_defaults(func=cmd_list)

    def add_training_args(p):
        p.add_argument("--dataset_dir", required=True,
                       help="a directory to train/evaluate -- one of this "
                       "package's own generated cells (KGs/synthetic_planar/<cell>/) "
                       "or an arbitrary external KG directory")
        p.add_argument("--models", default="TransE,DistMult,RotatE",
                       help="comma-separated model names (TransE, TransH, "
                       "RotatE, MuRE, DistMult, ComplEx)")
        p.add_argument("--protocol", default="both",
                       choices=["realization", "generalization", "both"])
        p.add_argument("--scoring_technique", default=ROSTER_DEFAULTS["scoring_technique"],
                       help=f"NegSample or KvsAll (default: {ROSTER_DEFAULTS['scoring_technique']})")
        p.add_argument("--embedding_dim", type=int, default=ROSTER_DEFAULTS["dim"],
                       help=f"embedding dimension (default: {ROSTER_DEFAULTS['dim']})")
        p.add_argument("--num_epochs", type=int, default=ROSTER_DEFAULTS["epochs"],
                       help=f"default: {ROSTER_DEFAULTS['epochs']}")
        p.add_argument("--lr", type=float, default=ROSTER_DEFAULTS["lr"],
                       help=f"learning rate (default: {ROSTER_DEFAULTS['lr']})")
        p.add_argument("--batch_size", type=int, default=ROSTER_DEFAULTS["batch_size"],
                       help=f"default: {ROSTER_DEFAULTS['batch_size']}")
        p.add_argument("--num_core", type=int, default=ROSTER_DEFAULTS["num_core"],
                       help=f"dataloader worker processes per run (default: "
                       f"{ROSTER_DEFAULTS['num_core']})")
        p.add_argument("--device", default=ROSTER_DEFAULTS["device"],
                       choices=["auto", "cpu", "gpu"],
                       help=f"train on the GPU when one is visible ('auto', "
                       f"the default), or force either way. GPU is ~5x faster "
                       f"per run here and gives the same Hits@1/MRR")
        p.add_argument("--neg_ratio", type=int, default=ROSTER_DEFAULTS["neg_ratio"],
                       help=f"negative samples per positive, NegSample only "
                       f"(default: {ROSTER_DEFAULTS['neg_ratio']})")
        p.add_argument("--seed", type=int, default=ROSTER_DEFAULTS["seed"],
                       help=f"default: {ROSTER_DEFAULTS['seed']}")
        p.add_argument("--margin", type=float, default=None,
                       help="override the margin for every model trained in "
                       "this run. Left out, each model uses its own default "
                       f"({DEFAULT_MARGINS}); inert for MuRE, DistMult and "
                       "ComplEx, whose scores carry no margin term")
        p.add_argument("--sampling", default=ROSTER_DEFAULTS["sampling"],
                       choices=sorted(["uniform", "self_only"]),
                       help=f"NegSample negative-sampling mode (default: "
                       f"{ROSTER_DEFAULTS['sampling']}), see exp_runner/hard_negative.py")
        p.add_argument("--freeze_transh_normal", action="store_true",
                       help="freeze TransH projection normals at initialization")
        biases = p.add_mutually_exclusive_group()
        biases.add_argument("--zero_entity_bias", action="store_true",
                            help="freeze MuRE entity biases to zero")
        biases.add_argument("--tie_entity_bias", action="store_true",
                            help="project each MuRE bias table to its mean after each step")
        p.add_argument("--freeze_relation_scaling", action="store_true",
                       help="MuRE-only ablation: pin MuRE's "
                       "relation-scaling table to ones, giving it TransE's "
                       "relation map exactly")
        p.add_argument("--eval_every_n_epochs", type=int, default=ROSTER_DEFAULTS["eval_every_n_epochs"],
                       help="evaluate the in-training model every N epochs; "
                       f"0 disables (default: {ROSTER_DEFAULTS['eval_every_n_epochs']})")
        p.add_argument("--eval_at_epochs", default="",
                       help="comma-separated 1-indexed epoch numbers to "
                       "additionally evaluate at")
        p.add_argument("--experiment_dir", default=None,
                       help="explicit output directory, reused as-is for "
                       "every (protocol, model) trained in this invocation")
        p.add_argument("--dicee_args", type=json.loads, default={},
                       help="JSON of any other dicee Namespace field, applied "
                       "on top of the flags above")
        p.add_argument("--force", action="store_true", help="redo even if outputs exist")

    def add_eval_model_flag(p):
        p.add_argument("--eval_model", default=None,
                       help="which split(s) to print MRR/H@k for right after "
                       "training. Default: 'train' under realization, "
                       "'train_test' under generalization. 'None' disables.")

    p_gen = sub.add_parser("generate", help="generate synthetic KGs")
    p_gen.add_argument("--cells", default=None,
                       help="comma-separated cell names (default: all, see `list`)")
    p_gen.add_argument("--n_nodes", type=int, default=suite.DEFAULT_N_NODES,
                       help=f"node count per cell (default: {suite.DEFAULT_N_NODES})")
    p_gen.add_argument("--gen_seed", type=int, default=suite.DEFAULT_GEN_SEED,
                       help=f"generation seed (default: {suite.DEFAULT_GEN_SEED})")
    p_gen.add_argument("--cf_target", type=float, default=None,
                       help="target collapse_fraction; default per-cell tuned load")
    p_gen.add_argument("--test_frac", type=float, default=0.1,
                       help="fraction of each relation's triples held out to test")
    p_gen.add_argument("--force", action="store_true", help="redo even if outputs exist")
    p_gen.set_defaults(func=cmd_generate)

    p_dial = sub.add_parser(
        "dial", help="generate a sweep beyond the default cell suite -- "
        "vocabulary/subdivision/r-axis/symmetric dials; omit --name to list them")
    p_dial.add_argument("name", nargs="?", default=None,
                        help="dial name (see patternkg/dials.py's DIALS registry)")
    p_dial.add_argument("--params", type=json.loads, default={},
                        help="JSON kwargs passed to the dial's run(), e.g. "
                        "'{\"method\": \"dose_splits\", \"arms\": [\"apol\"]}' "
                        "-- overrides that dial's own defaults")
    p_dial.set_defaults(func=cmd_dial)

    p_sweep = sub.add_parser(
        "sweep", help="run a multi-run training grid beyond single-cell "
        "train/evaluate -- load-sweep/capacity/negsample/realkg-cities "
        "grids; omit --name to list them")
    p_sweep.add_argument("name", nargs="?", default=None,
                         help="sweep name (see exp_runner/sweeps.py's SWEEPS registry)")
    p_sweep.add_argument("--params", type=json.loads, default={},
                         help="JSON kwargs passed to the sweep's run(), e.g. "
                         "'{\"cells\": [\"apol\"], \"epochs\": [300]}' -- "
                         "overrides that sweep's own defaults")
    p_sweep.set_defaults(func=cmd_sweep)

    p_train = sub.add_parser("train", help="train models (no evaluation)")
    add_training_args(p_train)
    add_eval_model_flag(p_train)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="load trained models, compute MRR")
    add_training_args(p_eval)
    p_eval.set_defaults(func=cmd_evaluate)

    p_queue = sub.add_parser(
        "queue", help="run a file of training commands, at most --jobs at once")
    p_queue.add_argument("--file", default="-",
                         help="job file ('label<TAB>command' per line), "
                         "or '-' for stdin (default)")
    p_queue.add_argument("--jobs", type=int, default=1,
                         help="how many to run concurrently (default: 1)")
    p_queue.add_argument("--log_dir", default=None,
                         help="directory for one log file per job; without it "
                         "parallel jobs interleave on the terminal")
    p_queue.add_argument("--stop_on_error", action="store_true",
                         help="abandon the queue on the first failure "
                         "(default: run every job, report failures at the end)")
    p_queue.set_defaults(func=cmd_queue)

    p_run = sub.add_parser("run", help="train + evaluate (does not generate)")
    add_training_args(p_run)
    add_eval_model_flag(p_run)
    p_run.set_defaults(func=cmd_run)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
