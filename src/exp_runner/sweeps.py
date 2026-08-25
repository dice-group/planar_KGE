"""Bespoke multi-run training sweeps: paper-specific grids over
(cell/city, model, hyperparams) needed by scripts/02, 09 and 10, on top of
the single-cell path `main.py train` already covers. Each class is
reachable through `main.py sweep <name> --params '{...}'`. All training
goes through `exp_runner.trainer.Trainer`/`ModelRoster`, all scoring
through `evaluation.evaluator.Evaluator` -- these classes only own the
grid and the run-dir naming.
"""

import json
import os
from pathlib import Path

from evaluation import ExpDir
from evaluation.evaluator import Evaluator
from patternkg import suite

from .trainer import ModelRoster, Trainer

ROOT = Path(__file__).resolve().parents[2]
KGS = ROOT / "KGs"
EXP = ExpDir(ROOT / "Experiments")


class Sweep:
    name = "abstract"

    def run(self, **kwargs) -> list[dict]:  # pragma: no cover
        raise NotImplementedError


def _train_and_evaluate(graph_path: str, run_dir: Path, model: str,
                        roster: ModelRoster, protocol: str, force: bool,
                        eval_path: str | None = None) -> dict:
    """Train (skip if model.pt present) then evaluate (skip if
    eval_report.json present) -- the block every sweep script repeats."""
    if not (run_dir / "model.pt").exists() or force:
        Trainer(roster).run(graph_path, str(run_dir), model, protocol)
    return Evaluator(str(run_dir)).evaluate(graph_path, protocol, eval_path)


# --------------------------------------------------------------------- #
class LoadSweepTrainer(Sweep):
    """Fig 1's load-sweep suite at neg_ratio=50/epochs=300 (sec:res-dose),
    thinned to `thin` dose points per family so the model x family grid
    stays tractable. Run-dir suffix `_nr{neg_ratio:03d}_e{epochs}_real`."""
    name = "load_sweep"

    DEFAULT_MODELS = ("TransE", "TransH", "RotatE", "MuRE", "ComplEx")

    @staticmethod
    def _thin_indices(n, k):
        if k >= n:
            return list(range(n))
        if k <= 1:
            return [n // 2]
        return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})

    def run(self, models=None, neg_ratio: int = 50, epochs: int = 300,
           dim: int = 32, thin: int = 5, tags=None, force: bool = False) -> list[dict]:
        from evaluation.build_story_tables import LOAD_TAGS, discover_cells

        models = models or self.DEFAULT_MODELS
        tags = tags or LOAD_TAGS
        suffix = f"_nr{neg_ratio:03d}_e{epochs}_real"
        roster_kwargs = dict(dim=dim, epochs=epochs, neg_ratio=neg_ratio)

        by_tag = {}
        for suite_name, cell, d, run_prefix in discover_cells():
            if not suite_name.startswith("load_"):
                continue
            by_tag.setdefault(suite_name[len("load_"):], []).append((cell, d, run_prefix))

        rows, n_trained, n_skipped = [], 0, 0
        for tag in tags:
            cells = sorted(by_tag.get(tag, []), key=lambda c: c[0])
            for i in self._thin_indices(len(cells), thin):
                cell, d, run_prefix = cells[i]
                graph_path = str(d / "full_graph.txt")
                for model in models:
                    run_dir = EXP / f"{run_prefix}_{model}{suffix}"
                    if (run_dir / "eval_report.json").exists() and not force:
                        n_skipped += 1
                        continue
                    roster = ModelRoster(models=(model,), **roster_kwargs)
                    report = _train_and_evaluate(graph_path, run_dir, model, roster,
                                                 "realization", force)
                    print(f"load_{tag}/{cell}/{model}: MRR={report['MRR']:.4f}")
                    rows.append({"tag": tag, "cell": cell, "model": model, **report})
                    n_trained += 1
        print(f"\n{n_trained} trained/evaluated, {n_skipped} already cached")
        return rows


# --------------------------------------------------------------------- #
class CapacitySweepTrainer(Sweep):
    """The embedding-dimension x scoring x epoch sweep behind
    sec:res-capacity: does added capacity or optimization budget relieve
    the closure constraint? Run dirs: Experiments/capacity/
    cap_<cell>_<model>_<scoring>_d<dim>_e<epochs>[_s<seed>]_real."""
    name = "capacity"

    DEFAULT_CELLS = ("apol", "grid", "triflip")
    DEFAULT_MODELS = ("TransE", "ComplEx", "RotatE", "MuRE")
    DEFAULT_DIMS = (16, 32, 64, 128, 256, 512)
    DEFAULT_EPOCHS = (300, 600)
    DEFAULT_SCORINGS = ("ns50", "kva")
    # scoring tag -> ModelRoster kwargs; only the estimator (and its
    # neg_ratio) differ, isolating the scoring effect.
    SCORING_KWARGS = {
        "ns50": dict(scoring_technique="NegSample", neg_ratio=50),
        "kva":  dict(scoring_technique="KvsAll", neg_ratio=10),
    }

    @staticmethod
    def _cell_graph_path(cell: str) -> str:
        return str(KGS / "synthetic_planar" / suite.cell(cell).dir_name / "full_graph.txt")

    @staticmethod
    def _run_name(cell, model, scoring, dim, epochs, seed):
        seed_suffix = "" if seed == 0 else f"_s{seed}"
        return f"cap_{cell}_{model}_{scoring}_d{dim}_e{epochs}{seed_suffix}_real"

    def run(self, cells=None, models=None, dims=None, scorings=None,
           seeds=(0, 1, 2), epochs=None, force: bool = False) -> list[dict]:
        cells = cells or self.DEFAULT_CELLS
        models = models or self.DEFAULT_MODELS
        dims = dims or self.DEFAULT_DIMS
        scorings = scorings or self.DEFAULT_SCORINGS
        epochs_list = epochs or self.DEFAULT_EPOCHS
        outdir = ROOT / "Experiments" / "capacity"
        outdir.mkdir(parents=True, exist_ok=True)

        total = len(cells) * len(models) * len(dims) * len(scorings) * len(seeds) * len(epochs_list)
        print(f"capacity sweep: {total} runs "
              f"({len(cells)} cells x {len(models)} models x {len(dims)} dims x "
              f"{len(scorings)} scorings x {len(seeds)} seeds x "
              f"{len(epochs_list)} epoch-counts {list(epochs_list)})", flush=True)

        rows, n_trained, n_skipped = [], 0, 0
        for cell in cells:
            graph_path = self._cell_graph_path(cell)
            for ep in epochs_list:
                for scoring in scorings:
                    for model in models:
                        for dim in dims:
                            for seed in seeds:
                                name = self._run_name(cell, model, scoring, dim, ep, seed)
                                run_dir = outdir / name
                                if (run_dir / "eval_report.json").exists() and not force:
                                    n_skipped += 1
                                    continue
                                roster = ModelRoster(
                                    models=(model,), dim=dim, epochs=ep, seed=seed,
                                    batch_size=512, lr=0.05, **self.SCORING_KWARGS[scoring])
                                report = _train_and_evaluate(graph_path, run_dir, model,
                                                             roster, "realization", force)
                                print(f"[done] {cell}/{model}/{scoring}/d{dim}/e{ep}/s{seed}: "
                                      f"H@1={report['H@1']:.4f} MRR={report['MRR']:.4f}", flush=True)
                                rows.append({"cell": cell, "model": model, "scoring": scoring,
                                            "dim": dim, "epochs": ep, "seed": seed, **report})
                                n_trained += 1
        print(f"\n{n_trained} trained/evaluated, {n_skipped} already cached")
        return rows


# --------------------------------------------------------------------- #
class SelfslotRoadsTrainer(Sweep):
    """The reserved-negative-slot intervention (sec:res-negsample) on Paris
    and Rome: TransE/TransH (the self-candidate models) and ComplEx (the
    control) under `uniform` vs. `self_only` sampling, at Berlin's arm's
    base config. Sequential and in-process only -- these graphs are larger
    than any cell the (absent, in this package) dispatcher has profiled,
    and hand-launched parallelism previously OOM'd the shared GPU. Seed-
    outer ordering so stopping early leaves a seed-matched pair per city."""
    name = "selfslot_roads"

    CITIES = (("paris", "KGs/osm_cities/paris"), ("rome", "KGs/osm_cities/rome"))
    MODELS = ("TransE", "TransH", "ComplEx")
    ARMS = (("uniform", "uniform"), ("selfslot", "self_only"))
    BASE = dict(dim=32, epochs=300, neg_ratio=50, batch_size=512, lr=0.05)

    def _jobs(self, seeds):
        """Seed-outer, then city, then model, then arm."""
        for seed in seeds:
            for ctag, cpath in self.CITIES:
                for model in self.MODELS:
                    for atag, mode in self.ARMS:
                        name = f"{ctag}_{model}_{atag}_s{seed}"
                        yield name, ctag, cpath, model, mode, seed

    def run(self, seeds=(0, 1, 2, 3, 4), dry_run: bool = False,
           force: bool = False) -> list[dict]:
        out_root = ROOT / "Experiments" / "selfslot_roads"
        todo = list(self._jobs(seeds))
        print(f"{len(todo)} runs, sequential, seed-outer over {list(seeds)}\n", flush=True)

        rows = []
        for i, (name, ctag, cpath, model, mode, seed) in enumerate(todo, 1):
            run_dir = out_root / name
            if (run_dir / "eval_report.json").exists() and not force:
                print(f"[{i}/{len(todo)}] {name}: cached, skipping", flush=True)
                continue
            if dry_run:
                print(f"[{i}/{len(todo)}] {name}  (dry-run)", flush=True)
                continue
            graph_path = str(ROOT / cpath / "full_graph.txt")
            roster = ModelRoster(models=(model,), seed=seed, sampling=mode,
                                 scoring_technique="NegSample", **self.BASE)
            print(f"[{i}/{len(todo)}] {name} starting", flush=True)
            report = _train_and_evaluate(graph_path, run_dir, model, roster,
                                         "realization", force)
            print(f"[{i}/{len(todo)}] {name} done: MRR={report['MRR']:.4f}", flush=True)
            rows.append({"city": ctag, "model": model, "arm": mode, "seed": seed, **report})
        return rows


# --------------------------------------------------------------------- #
class RealKGCitiesTrainer(Sweep):
    """Base-config re-run of the city drive networks (sec:res-rankone,
    tab:cities): Berlin/Paris/Rome, realization protocol, MRR/Hits@k. Run
    dirs: Experiments/realkg_base/<city>_<model>_nr<nr>_e<epochs>_d<dim>_real
    -- road_symmetry_slice.py depends on this naming."""
    name = "realkg_cities"

    DEFAULT_MODELS = ("TransE", "TransH", "RotatE", "MuRE", "DistMult", "ComplEx")
    # (city tag, source raw-triples file) -- used only if present; every
    # city otherwise already ships pre-extracted at KGs/osm_cities/<tag>/.
    CITY_SRC = {
        "berlin": ROOT / "experiment_old/planar_kgs/Berlin_OSM/berlin_all_triples.txt",
        "paris":  ROOT / "experiment_old/planar_kgs/Paris_OSM/paris_all_triples.txt",
        "rome":   ROOT / "experiment_old/planar_kgs/Rome_OSM/rome_all_triples.txt",
    }

    @staticmethod
    def _run_name(city, model, neg_ratio, epochs, dim):
        return f"{city}_{model}_nr{neg_ratio:03d}_e{epochs}_d{dim}_real"

    def _setup_city_cell(self, tag: str) -> Path | None:
        """Return the city's full_graph.txt path, copying it in from
        CITY_SRC first if it isn't already on disk and a source is."""
        cell = KGS / "osm_cities" / tag
        graph = cell / "full_graph.txt"
        if graph.exists():
            return graph
        src = self.CITY_SRC.get(tag)
        if not src or not src.exists():
            print(f"  city {tag}: no full_graph.txt and no source at {src} -- skipping")
            return None
        import shutil
        import tempfile
        cell.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(cell), suffix=".tmp")
        os.close(fd)
        shutil.copyfile(src, tmp)
        os.replace(tmp, graph)
        return graph

    def run(self, cities=("berlin", "paris", "rome"), models=None, dim: int = 32,
           epochs: int = 300, neg_ratio: int = 50, seed: int = 0,
           force: bool = False) -> list[dict]:
        models = models or self.DEFAULT_MODELS
        outdir = ROOT / "Experiments" / "realkg_base"
        outdir.mkdir(parents=True, exist_ok=True)

        rows = []
        for city in cities:
            graph = self._setup_city_cell(city)
            if graph is None:
                continue
            for model in models:
                run_dir = outdir / self._run_name(city, model, neg_ratio, epochs, dim)
                if (run_dir / "eval_report.json").exists() and not force:
                    r = json.load(open(run_dir / "eval_report.json"))
                    print(f"  {city}/{model}: cached MRR={r['MRR']:.4f} H@1={r['H@1']:.4f}")
                    rows.append({"city": city, "model": model, **r})
                    continue
                roster = ModelRoster(models=(model,), dim=dim, epochs=epochs,
                                     neg_ratio=neg_ratio, seed=seed, batch_size=512,
                                     lr=0.05, scoring_technique="NegSample")
                report = _train_and_evaluate(str(graph), run_dir, model, roster,
                                             "realization", force)
                print(f"  {city}/{model}: MRR={report['MRR']:.4f} H@1={report['H@1']:.4f} "
                      f"H@3={report['H@3']:.4f} H@10={report['H@10']:.4f}")
                rows.append({"city": city, "model": model, **report})

        summary = {"cities": {f"{r['city']}/{r['model']}": r for r in rows}}
        (outdir / "realkg_base_summary.json").write_text(json.dumps(summary, indent=2))
        return rows


SWEEPS = {cls.name: cls for cls in
         (LoadSweepTrainer, CapacitySweepTrainer, SelfslotRoadsTrainer, RealKGCitiesTrainer)}
