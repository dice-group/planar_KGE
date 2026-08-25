#!/usr/bin/env python3
"""dose_response.py -- dose/response readouts for this project's dial and
sweep suites: read manifest.json + eval_report.json across a family of cells
ordered by some dose (subdivision depth, monochromatic fraction, beta/R,
alpha, ...), print an MRR table, and Spearman-correlate dose against
outcome. `DoseResponse` holds the shared plumbing (path roots, JSON
readers, Spearman printer); each subclass below only encodes what actually
varies between suites: its cell-naming scheme and its table columns.

Usage:
    .venv/bin/python src/evaluation/dose_response.py <analysis> [--help]

Analyses: girth-dial, girth-dims, mono-dial, parity-dial, zipf-dial,
cf-sweep, load-sweep, load-sweep-seeds, l2-dial, sym-variant,
reciprocal-factorial, seeded-replicates.
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.evaluator import Evaluator  # noqa: E402
from evaluation import ExpDir  # noqa: E402
from evaluation.build_story_tables import LOAD_TAGS  # noqa: E402

KGS = ROOT / "KGs" / "synthetic_planar"
EXP = ExpDir(ROOT / "Experiments")


class DoseResponse:
    """Shared plumbing: manifest/report readers and a Spearman printer.
    Subclasses implement `add_arguments(ap)` and `run(args)`."""

    @staticmethod
    def manifest(cell_dir):
        return json.load(open(Path(cell_dir) / "manifest.json"))

    @staticmethod
    def report(run_dir):
        p = Path(run_dir) / "eval_report.json"
        return json.load(open(p)) if p.exists() else None

    @staticmethod
    def bg_mrr(report):
        return report and report.get("by_role", {}).get("background", {}).get("MRR")

    @staticmethod
    def spearman(xs, ys, label):
        rho, p = spearmanr(xs, ys)
        print(f"  Spearman({label}) = {rho:+.3f} (p={p:.3g})")
        return rho, p

    def add_arguments(self, ap):
        pass

    def run(self, args):
        raise NotImplementedError


class GirthDial(DoseResponse):
    """girth dial -- MRR vs subdivision depth sub_k at fixed beta/R.

    Within a base, beta, R (and so beta/R) are constant by construction --
    the only mover is cycle length / distinct-relation slots per cycle
    (T1c's denominator). The tree base is the beta=0 size-drift control:
    its MRR trend across sub_k shows what entity-count growth alone costs,
    since it has no cycles to dilute. Headline MRR and the background-role
    slice are both reported; closure damage lives in the background role.
    """

    DEFAULT_BASES = ("apol", "outer", "tree")
    DEFAULT_MODELS = ("TransE", "ComplEx")
    SUB_KS = (0, 1, 2, 3)

    def add_arguments(self, ap):
        ap.add_argument("--bases", default=",".join(self.DEFAULT_BASES))
        ap.add_argument("--models", default=",".join(self.DEFAULT_MODELS))

    def run(self, args):
        for base in args.bases.split(","):
            print(f"=== girth dial: {base} (subdivision at fixed beta) ===")
            for model in args.models.split(","):
                rows = []
                for k in self.SUB_KS:
                    cell = KGS / "girth_dial" / f"{base}_k{k}"
                    run = EXP / f"girth_{base}_k{k}_{model}_real"
                    report = self.report(run)
                    if report is None:
                        print(f"  [skip] {run.name} not evaluated yet")
                        continue
                    manifest = self.manifest(cell)
                    rows.append({
                        "k": k, "n": manifest["topology"]["n"],
                        "m": manifest["topology"]["m"], "beta": manifest["topology"]["beta"],
                        "mrr": report["MRR"], "bg_mrr": self.bg_mrr(report),
                    })
                if not rows:
                    continue
                print(f" [{model}]")
                print(f"  {'sub_k':>5s} {'n':>6s} {'m':>6s} {'beta':>5s} "
                      f"{'MRR':>7s} {'bg MRR':>7s}")
                for r in rows:
                    print(f"  {r['k']:5d} {r['n']:6d} {r['m']:6d} {r['beta']:5d} "
                          f"{r['mrr']:7.4f} {r['bg_mrr']:7.4f}")
                if len(rows) >= 3:
                    ks = [r["k"] for r in rows]
                    self.spearman(ks, [r["mrr"] for r in rows], "sub_k, MRR   ")
                    self.spearman(ks, [r["bg_mrr"] for r in rows], "sub_k, bg MRR")
            print()


class GirthDims(DoseResponse):
    """girth-dial dimension sweep -- MRR as k x embedding-dim, the
    dimension-invariance check: is the subdivision contrast (apol k=0
    cratered vs k=3 near-ceiling at identical beta/R) a closure effect or a
    capacity effect? TransE's k=0 damage should be FLAT across d=16..256;
    ComplEx's small-d deficits, if any, should shrink with capacity.
    """

    DEFAULT_KS = (0, 1, 3)
    DEFAULT_DIMS = (16, 32, 64, 128, 256)
    DEFAULT_MODELS = ("TransE", "ComplEx")

    def add_arguments(self, ap):
        ap.add_argument("--ks", default=",".join(str(k) for k in self.DEFAULT_KS))
        ap.add_argument("--dims", default=",".join(str(d) for d in self.DEFAULT_DIMS))
        ap.add_argument("--models", default=",".join(self.DEFAULT_MODELS))

    @staticmethod
    def run_dir(k, model, dim):
        if dim == 32:  # round-1 naming had no _d32 suffix
            return EXP / f"girth_apol_k{k}_{model}_real"
        return EXP / f"girth_apol_k{k}_{model}_d{dim}_real"

    def run(self, args):
        ks = tuple(int(k) for k in args.ks.split(","))
        dims = tuple(int(d) for d in args.dims.split(","))
        for model in args.models.split(","):
            print(f"=== girth-dial dimension sweep: {model} "
                  f"(apol, beta/R=62.3 at every cell) ===")
            print(f"  {'':>6s}" + "".join(f" {'d=' + str(d):>8s}" for d in dims))
            for k in ks:
                cols = []
                for dim in dims:
                    r = self.report(self.run_dir(k, model, dim))
                    cols.append(f" {r['MRR']:8.4f}" if r else f" {'--':>8s}")
                print(f"  k={k:<4d}" + "".join(cols))
            print()


class MonoDial(DoseResponse):
    """mono dial -- T1b monochromatic-cycle fraction: per dose, realized
    mono fraction, headline MRR, background-role MRR, and the per-relation
    split that carries the causal claim (mono-hit vs untouched background
    relations). T1b predicts the mono-hit group craters for TransE while
    untouched siblings hold; ComplEx is the null.
    """

    DEFAULT_BASES = ("apol", "outer")
    DEFAULT_MODELS = ("TransE", "DistMult", "ComplEx")
    FRACS = ("f000", "f010", "f025", "f050", "f075", "f100")

    def add_arguments(self, ap):
        ap.add_argument("--bases", default=",".join(self.DEFAULT_BASES))
        ap.add_argument("--models", default=",".join(self.DEFAULT_MODELS))

    @staticmethod
    def group_mrr(ranks, triples, rels):
        rrs = [(1 / tr + 1 / hr) / 2
               for (h, r, t), rk in zip(triples, ranks)
               if rk is not None and r in rels
               for tr, hr in (rk,)]
        return (sum(rrs) / len(rrs), len(rrs)) if rrs else (None, 0)

    def run(self, args):
        for base in args.bases.split(","):
            print(f"=== mono dial: {base} (T1b monochromatic-cycle fraction) ===")
            for model in args.models.split(","):
                rows, seen_datasets = [], set()
                for f in self.FRACS:
                    cell = KGS / "mono_dial" / f"{base}_{f}"
                    run = EXP / f"mono_{base}_{f}_{model}_real"
                    report = self.report(run)
                    if not cell.exists() or report is None:
                        continue
                    manifest = self.manifest(cell)
                    realized = manifest["realized"]
                    frac = realized.get("mono_cycle_frac_realized", 0.0)
                    # duplicate saturated cells (identical realized dose)
                    # add no information -- keep the first
                    key = (frac, realized.get("n_mono_cycles", 0))
                    if key in seen_datasets:
                        continue
                    seen_datasets.add(key)

                    graph_path = str(cell / "full_graph.txt")
                    triples = [tuple(line.split("\t"))
                               for line in open(graph_path).read().splitlines()]
                    bg_triples = [t for t in triples if t[1].startswith("rB")]
                    mono_rels = set(realized.get("mono_relations", []))
                    bg_rels = {t[1] for t in bg_triples}

                    ev = Evaluator(str(run))
                    ranks = ev.per_triple_ranks(bg_triples, graph_path)
                    mono_mrr, n_mono = self.group_mrr(ranks, bg_triples, mono_rels)
                    untouched_mrr, n_unt = self.group_mrr(ranks, bg_triples, bg_rels - mono_rels)
                    rows.append({
                        "cell": f, "frac": frac, "mrr": report["MRR"],
                        "bg_mrr": self.bg_mrr(report),
                        "mono_mrr": mono_mrr, "n_mono": n_mono,
                        "untouched_mrr": untouched_mrr, "n_untouched": n_unt,
                    })
                if not rows:
                    continue
                print(f" [{model}]")
                print(f"  {'cell':>5s} {'frac':>6s} {'MRR':>7s} {'bg MRR':>7s} "
                      f"{'mono-hit':>9s} {'(n)':>6s} {'untouched':>9s} {'(n)':>6s}")
                for r in rows:
                    # either group can be empty: no mono relations at f=0;
                    # no untouched siblings once round-robin has hit every
                    # background relation
                    mono = f"{r['mono_mrr']:.4f}" if r["mono_mrr"] is not None else "    --"
                    unt = (f"{r['untouched_mrr']:.4f}"
                           if r["untouched_mrr"] is not None else "    --")
                    print(f"  {r['cell']:>5s} {r['frac']:6.3f} {r['mrr']:7.4f} "
                          f"{r['bg_mrr']:7.4f} {mono:>9s} {r['n_mono']:6d} "
                          f"{unt:>9s} {r['n_untouched']:6d}")
                if len(rows) >= 3:
                    fr = [r["frac"] for r in rows]
                    self.spearman(fr, [r["mrr"] for r in rows], "frac, MRR   ")
                    self.spearman(fr, [r["bg_mrr"] for r in rows], "frac, bg MRR")
            print()


class ParityDial(DoseResponse):
    """parity dial -- MRR by arm x chord dose (odd3/even4/odd5), matched
    beta/R across arms. Length mechanism (T1c) orders odd3 < even4 < odd5;
    a parity mechanism moves both odd arms off even4 the same direction.
    TransE is parity-blind; RotatE (2-torsion) is the one model licensed
    to care about parity; DistMult/ComplEx are no-closure nulls.
    """

    ARMS = ("odd3", "even4", "odd5")
    DEFAULT_MODELS = ("TransE", "DistMult", "ComplEx", "RotatE")
    DEFAULT_DOSES = (120, 240, 480)

    def add_arguments(self, ap):
        ap.add_argument("--models", default=",".join(self.DEFAULT_MODELS))
        ap.add_argument("--doses", default=",".join(str(d) for d in self.DEFAULT_DOSES))

    def load(self, cell, model):
        report = self.report(EXP / f"parity_{cell}_{model}_real")
        if report is None:
            return None
        manifest = self.manifest(KGS / "parity_dial" / cell)
        return {"mrr": report["MRR"], "bg_mrr": self.bg_mrr(report),
                "beta": manifest["topology"]["beta"]}

    def run(self, args):
        doses = tuple(int(d) for d in args.doses.split(","))
        for model in args.models.split(","):
            print(f"=== parity dial: {model} (grid + matched-beta chord arms) ===")
            base = self.load("base_c000", model)
            if base:
                print(f"  base (no chords, beta={base['beta']}): "
                      f"MRR={base['mrr']:.4f} bg={base['bg_mrr']:.4f}")
            print(f"  {'dose':>5s} {'beta':>5s}" +
                  "".join(f" {arm + ' MRR':>10s} {arm + ' bg':>9s}" for arm in self.ARMS))
            arm_series = {arm: [] for arm in self.ARMS}
            for dose in doses:
                cols, beta = [], None
                for arm in self.ARMS:
                    r = self.load(f"{arm}_c{dose:03d}", model)
                    if r is None:
                        cols.append("        --        --")
                        continue
                    beta = r["beta"]
                    arm_series[arm].append(r)
                    cols.append(f" {r['mrr']:10.4f} {r['bg_mrr']:9.4f}")
                print(f"  {dose:5d} {beta if beta else 0:5d}" + "".join(cols))
            for arm in self.ARMS:
                rs = arm_series[arm]
                if base and len(rs) == len(doses):
                    xs = (0,) + doses
                    ys = [base["mrr"]] + [r["mrr"] for r in rs]
                    self.spearman(xs, ys, f"dose, MRR [{arm}]")
            print()


class ZipfDial(DoseResponse):
    """zipf dial (R6) -- does the L_2 load story survive when background
    relation frequencies are skewed to look like a real KG's, instead of
    the near-uniform-by-construction default? beta/R is fixed across the
    dial, so any MRR movement is a pure frequency-skew effect. Also
    compares, per relation and per alpha: Spearman(triple_count, MRR) vs
    Spearman(L_2(r), MRR) -- if L_2 keeps dominating raw frequency as
    alpha climbs, the load fit is frequency-robust.
    """

    def add_arguments(self, ap):
        ap.add_argument("--bases", default="apol,outer")

    def run(self, args):
        from evaluation.build_story_tables import cycle_features

        for base in args.bases.split(","):
            cells = sorted((d for d in (KGS / "zipf_dial").glob(f"{base}_a*")
                             if "_s" not in d.name),
                            key=lambda d: int(d.name.split("_a")[1]))
            if not cells:
                print(f"[{base}] no zipf_dial cells found -- run "
                      f"`generate_zipf_dial.py` first")
                continue
            print(f"\n=== {base} ===")
            models = ("TransE", "DistMult", "ComplEx")
            print(f"{'cell':<14}{'alpha':>7}{'gini':>7}{'max/med':>9}"
                  + "".join(f"{m + ' MRR':>14}" for m in models))
            for d in cells:
                man = self.manifest(d)
                r = man["realized"]
                alpha = int(d.name.split("_a")[1].split("_")[0]) / 100
                row = f"{d.name:<14}{alpha:7.2f}{r['freq_gini']:7.3f}{r['freq_max_over_med']:9.1f}"
                for m in models:
                    rep = self.report(EXP / f"zipf_{d.name}_{m}_real")
                    row += f"{(rep['MRR'] if rep else float('nan')):14.4f}"
                print(row)

            print(f"\n  per-relation (TransE): Spearman(freq, MRR) vs Spearman(L_2, MRR)")
            for d in cells:
                run = EXP / f"zipf_{d.name}_TransE_real"
                if self.report(run) is None:
                    continue
                alpha = int(d.name.split("_a")[1].split("_")[0]) / 100
                graph_path = str(d / "full_graph.txt")
                triples = [tuple(line.split("\t"))
                           for line in open(graph_path).read().splitlines()]
                bg = [t for t in triples if t[1].startswith("rB")]
                freq = defaultdict(int)
                for h, rel, t in bg:
                    freq[rel] += 1
                _, _, load = cycle_features(graph_path)
                l2 = load[2.0]
                ev = Evaluator(str(run))
                ranks = ev.per_triple_ranks(bg, graph_path)
                rr, cnt = defaultdict(float), defaultdict(int)
                for (h, rel, t), rk in zip(bg, ranks):
                    if rk is None:
                        continue
                    rr[rel] += (1 / rk[0] + 1 / rk[1]) / 2
                    cnt[rel] += 1
                rels = [r for r in rr if cnt[r] > 0]
                mrr_by_rel = [rr[r] / cnt[r] for r in rels]
                rho_freq, p_freq = spearmanr([freq[r] for r in rels], mrr_by_rel)
                rho_l2, p_l2 = spearmanr([l2.get(r, 0.0) for r in rels], mrr_by_rel)
                print(f"    alpha={alpha:.2f}: n_rel={len(rels)} "
                      f"rho(freq,MRR)={rho_freq:+.3f} (p={p_freq:.3g})  "
                      f"rho(L_2,MRR)={rho_l2:+.3f} (p={p_l2:.3g})")


class CfSweep(DoseResponse):
    """cf_target sweep (item A, wide-range outer) -- dose = requested
    cf_target; mediator = Evaluator.inversion_consistency() (TransE's
    ||r+r_inv||, ComplEx's conjugacy error); outcome = the entailed Test
    MRR (by_role['inverse']['MRR'], not the blended headline).
    """

    CF_TARGETS = (0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
    MODELS = ("TransE", "ComplEx")

    def run(self, args):
        rows = {m: [] for m in self.MODELS}
        for cf in self.CF_TARGETS:
            name = f"cf{int(round(cf * 100)):03d}"
            cdir = KGS / "cf_sweep_outer" / name
            manifest = self.manifest(cdir)
            beta = manifest["topology"]["beta"]
            r_declared = manifest["realized"]["R_declared"]
            r_used = manifest["realized"]["R_used"]
            true_cf = min(beta, r_used) / r_declared

            for model in self.MODELS:
                rdir = EXP / f"cf_sweep_outer_{name}_{model}"
                report = self.report(rdir)
                if report is None:
                    print(f"[skip] {rdir} not evaluated yet")
                    continue
                inv = report.get("by_role", {}).get("inverse", {})
                med = Evaluator(str(rdir)).inversion_consistency()
                rows[model].append({
                    "cf_target": cf, "true_cf": true_cf, "beta": beta,
                    "R_declared": r_declared, "R_used": r_used,
                    "mediator_raw": med["mean_raw"], "mediator_normalized": med["mean_normalized"],
                    "outcome_mrr": inv.get("MRR", float("nan")), "n_inv_test": inv.get("n_triples", 0),
                })

        print("=== dose / mediator / outcome (outer, wide cf_target sweep) ===\n")
        for model in self.MODELS:
            rs = rows[model]
            if not rs:
                continue
            print(f"[{model}]")
            print(f"{'cf_target':>10s} {'true_cf':>8s} {'R_declared':>10s} "
                  f"{'mediator_raw':>13s} {'mediator_norm':>14s} {'outcome_MRR':>12s} {'n_inv':>6s}")
            for r in rs:
                print(f"{r['cf_target']:10.2f} {r['true_cf']:8.4f} {r['R_declared']:10d} "
                      f"{r['mediator_raw']:13.4f} {r['mediator_normalized']:14.4f} "
                      f"{r['outcome_mrr']:12.4f} {r['n_inv_test']:6d}")
            if len(rs) > 2:
                doses = [r["cf_target"] for r in rs]
                meds = [r["mediator_normalized"] for r in rs]
                outs = [r["outcome_mrr"] for r in rs]
                self.spearman(doses, meds, "dose, mediator   ")
                self.spearman(meds, outs, "mediator, outcome")
                self.spearman(doses, outs, "dose, outcome    ")
            print()


class LoadSweep(DoseResponse):
    """load sweep (item A, flagship) -- n_background swept log-spaced
    directly, covering beta/R_declared from concentrated (~50) to diluted
    (~0.6) on one fixed topology. dose = raw beta/R_declared; mediator =
    Evaluator.inversion_consistency(); outcome = Train MRR (realization
    protocol, aggregated over the whole graph).
    """

    DEFAULT_N_BACKGROUND_VALUES = (3, 5, 8, 14, 25, 45, 80, 140, 250, 450, 800)
    MODELS = ("TransE", "ComplEx")

    def add_arguments(self, ap):
        ap.add_argument("--tag", default="outer")
        ap.add_argument("--n-values", default=",".join(
            str(x) for x in self.DEFAULT_N_BACKGROUND_VALUES))

    def run(self, args):
        tag = args.tag
        n_background_values = tuple(int(x) for x in args.n_values.split(","))
        rows = {m: [] for m in self.MODELS}
        for n_bg in n_background_values:
            cell = KGS / f"load_sweep_{tag}" / f"nbg{n_bg:04d}"
            manifest = self.manifest(cell)
            beta = manifest["topology"]["beta"]
            r_declared = manifest["realized"]["R_declared"]
            dose = beta / r_declared

            for model in self.MODELS:
                rdir = EXP / f"load_sweep_{tag}_nbg{n_bg:04d}_{model}_real"
                report = self.report(rdir)
                if report is None:
                    print(f"[skip] {rdir} not evaluated yet")
                    continue
                med = Evaluator(str(rdir)).inversion_consistency()
                rows[model].append({
                    "n_background": n_bg, "dose": dose, "beta": beta, "R_declared": r_declared,
                    "mediator_raw": med["mean_raw"], "mediator_normalized": med["mean_normalized"],
                    "outcome_mrr": report["MRR"],
                })

        print(f"=== dose / mediator / outcome ({tag}, wide log-spaced n_background sweep) ===\n")
        for model in self.MODELS:
            rs = rows[model]
            if not rs:
                continue
            print(f"[{model}]")
            print(f"{'n_bg':>6s} {'dose(beta/R)':>12s} {'mediator_raw':>13s} "
                  f"{'mediator_norm':>14s} {'outcome_MRR':>12s}")
            for r in rs:
                print(f"{r['n_background']:6d} {r['dose']:12.3f} {r['mediator_raw']:13.4f} "
                      f"{r['mediator_normalized']:14.4f} {r['outcome_mrr']:12.4f}")
            doses = [r["dose"] for r in rs]
            meds = [r["mediator_normalized"] for r in rs]
            outs = [r["outcome_mrr"] for r in rs]
            self.spearman(doses, meds, "dose, mediator   ")
            self.spearman(meds, outs, "mediator, outcome")
            self.spearman(doses, outs, "dose, outcome    ")
            print()


class LoadSweepSeeds(DoseResponse):
    """load sweep, seed-averaged -- does averaging the inversion-
    consistency mediator over label seeds tighten up Spearman(dose,
    mediator), which was noisy on a single seed in `load-sweep`?
    """

    N_BACKGROUND_VALUES = (3, 5, 8, 14, 25, 45, 80, 140, 250, 450, 800)
    LABEL_SEEDS = (0, 1, 2)
    MODELS = ("TransE", "ComplEx")
    TAG = "outer"

    @classmethod
    def cell_dir(cls, n_bg, seed):
        suffix = "" if seed == 0 else f"_s{seed}"
        return KGS / f"load_sweep_{cls.TAG}" / f"nbg{n_bg:04d}{suffix}"

    @classmethod
    def run_dir(cls, n_bg, seed, model):
        suffix = "" if seed == 0 else f"_s{seed}"
        return EXP / f"load_sweep_{cls.TAG}_nbg{n_bg:04d}{suffix}_{model}_real"

    def run(self, args):
        rows = {m: [] for m in self.MODELS}
        for n_bg in self.N_BACKGROUND_VALUES:
            beta = r_declared = None
            per_seed = {m: {"mediator_norm": [], "outcome": []} for m in self.MODELS}

            for seed in self.LABEL_SEEDS:
                manifest = self.manifest(self.cell_dir(n_bg, seed))
                beta = manifest["topology"]["beta"]
                r_declared = manifest["realized"]["R_declared"]

                for model in self.MODELS:
                    rdir = self.run_dir(n_bg, seed, model)
                    report = self.report(rdir)
                    if report is None:
                        continue
                    med = Evaluator(str(rdir)).inversion_consistency()
                    per_seed[model]["mediator_norm"].append(med["mean_normalized"])
                    per_seed[model]["outcome"].append(report["MRR"])

            dose = beta / r_declared
            for model in self.MODELS:
                meds = per_seed[model]["mediator_norm"]
                outs = per_seed[model]["outcome"]
                if not meds:
                    continue
                rows[model].append({
                    "n_background": n_bg, "dose": dose,
                    "mediator_mean": sum(meds) / len(meds),
                    "mediator_std": (sum((x - sum(meds) / len(meds)) ** 2 for x in meds) / len(meds)) ** 0.5,
                    "n_seeds": len(meds), "outcome_mean": sum(outs) / len(outs),
                })

        print("=== seed-averaged (n=3) dose / mediator / outcome, outer sweep ===\n")
        for model in self.MODELS:
            rs = rows[model]
            print(f"[{model}]")
            print(f"{'n_bg':>6s} {'dose':>10s} {'mediator_mean':>14s} {'mediator_std':>13s} {'outcome_mean':>13s}")
            for r in rs:
                print(f"{r['n_background']:6d} {r['dose']:10.3f} {r['mediator_mean']:14.4f} "
                      f"{r['mediator_std']:13.4f} {r['outcome_mean']:13.4f}")
            doses = [r["dose"] for r in rs]
            meds = [r["mediator_mean"] for r in rs]
            outs = [r["outcome_mean"] for r in rs]
            self.spearman(doses, meds, "dose, mediator   ")
            self.spearman(meds, outs, "mediator, outcome")
            self.spearman(doses, outs, "dose, outcome    ")
            print()


class L2Dial(DoseResponse):
    """mono dial, re-read against realized L_2(cell) -- turns
    build_story_tables's alpha-ladder fit (alpha=2 as the best-fit slot-
    dilution exponent) into a per-cell, directly-computed dose instead of
    a pooled Spearman coefficient, so the fall in TransE MRR can be read
    straight off the L_2 axis, ascending, in one table.
    """

    MODELS = ("TransE", "DistMult", "ComplEx")
    BASES = ("apol", "outer", "grid")

    def add_arguments(self, ap):
        ap.add_argument("--plot", action="store_true",
                         help="also write docs/figures/l2_dial.png")

    def discover(self):
        """(base, cell_dir) for every primary-seed (label_seed=0) mono_dial
        cell with at least a TransE run trained, deduped on realized
        content (byte-identical saturated fracs skipped)."""
        seen, cells = {}, []
        for base in self.BASES:
            for d in sorted((KGS / "mono_dial").glob(f"{base}_f*")):
                if "_s" in d.name:
                    continue
                if self.report(EXP / f"mono_{d.name}_TransE_real") is None:
                    continue
                realized = self.manifest(d)["realized"]
                key = (base, realized.get("n_mono_cycles", 0))
                if key in seen:
                    continue
                seen[key] = d.name
                cells.append((base, d))
        return cells

    @staticmethod
    def mean_l2(load2):
        """Mean L_2(r) over the cell's background relations only (rB* --
        the role mono_cycle_frac actually targets)."""
        vals = [v for r, v in load2.items() if r.startswith("rB")]
        return statistics.mean(vals) if vals else 0.0

    def run(self, args):
        from evaluation.build_story_tables import cycle_features

        rows = []
        for base, d in self.discover():
            stats, part, load = cycle_features(d / "full_graph.txt")
            l2 = self.mean_l2(load[2.0])
            entry = {"base": base, "cell": d.name, "L2": l2}
            for model in self.MODELS:
                report = self.report(EXP / f"mono_{d.name}_{model}_real")
                entry[model] = report["MRR"] if report else None
                entry[model + "_bg"] = self.bg_mrr(report) if report else None
            rows.append(entry)
        rows.sort(key=lambda r: r["L2"])

        print("headline MRR (aggregate):")
        print(f"{'base':8} {'cell':12} {'L2':>8}  " + "  ".join(f"{m:>9}" for m in self.MODELS))
        for r in rows:
            vals = "  ".join(f"{r[m]:9.4f}" if r[m] is not None else f"{'--':>9}"
                              for m in self.MODELS)
            print(f"{r['base']:8} {r['cell']:12} {r['L2']:8.3f}  {vals}")

        print("\nbackground-role MRR (the role L2 is computed over):")
        print(f"{'base':8} {'cell':12} {'L2':>8}  " + "  ".join(f"{m:>9}" for m in self.MODELS))
        for r in rows:
            vals = "  ".join(f"{r[m + '_bg']:9.4f}" if r[m + "_bg"] is not None else f"{'--':>9}"
                              for m in self.MODELS)
            print(f"{r['base']:8} {r['cell']:12} {r['L2']:8.3f}  {vals}")

        print()
        for suffix, label in (("", "aggregate"), ("_bg", "background-role")):
            for model in self.MODELS:
                key = model + suffix
                pts = [(r["L2"], r[key]) for r in rows if r[key] is not None]
                if len(pts) < 4:
                    continue
                rho, p = spearmanr([x for x, _ in pts], [y for _, y in pts])
                print(f"Spearman(L2, {model} {label} MRR), pooled n={len(pts)}: "
                      f"rho={rho:+.3f} p={p:.4f}")

        if args.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            C = {"TransE": "#2a78d6", "DistMult": "#4a3aa7", "ComplEx": "#e87ba4"}
            MARK = {"apol": "o", "outer": "s", "grid": "^"}
            fig, ax = plt.subplots(figsize=(5.5, 4), dpi=130)
            for model in self.MODELS:
                for base in self.BASES:
                    pts = sorted((r["L2"], r[model + "_bg"]) for r in rows
                                 if r["base"] == base and r[model + "_bg"] is not None)
                    if not pts:
                        continue
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, color=C[model], marker=MARK[base],
                            linestyle="-", alpha=0.85,
                            label=f"{model} ({base})" if base == "apol" else None)
            for model in self.MODELS:
                ax.plot([], [], color=C[model], label=model)
            for base in self.BASES:
                ax.scatter([], [], color="gray", marker=MARK[base], label=base)
            ax.set_xlabel("realized mean L2(r) = mean_r sum_C m_C(r)/|l(C)|^2")
            ax.set_ylabel("background-role realization MRR")
            ax.set_title("mono-cycle-fraction dial: MRR vs. realized L2")
            ax.legend(fontsize=7, ncol=2)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            out = ROOT / "docs" / "figures" / "l2_dial.png"
            out.parent.mkdir(exist_ok=True)
            fig.savefig(out)
            print(f"\nwrote {out}")


class SymVariant(DoseResponse):
    """sym_variant cells -- does the symmetric role crater at every point
    on the beta/R ladder (T5, load-independent), and does adding it move
    the BACKGROUND role's own beta/R dose-response (T1)?
    """

    MODELS = ("TransE", "DistMult", "ComplEx")
    LADDER = ("tree", "outer", "serpar", "grid", "triflip", "apol", "bipart")
    BASE_DIR = {
        "tree": "tree_n1000", "outer": "outer_n1000_cf1.0", "serpar": "serpar_n1000",
        "grid": "grid_r32_c32", "triflip": "triflip_n1000_fpe10", "apol": "apol_n1000",
        "bipart": "bipart_n1000",
    }

    @staticmethod
    def sym_mrr(report):
        return report.get("by_role", {}).get("symmetric", {}).get("MRR")

    @staticmethod
    def fmt(x, spec=".4f"):
        return format(x, spec) if x is not None else "--"

    def run(self, args):
        base_report = json.load(open(EXP / "report.json"))["realization"]

        rows = []
        for name in self.LADDER:
            man = self.manifest(KGS / "sym_variant" / f"{name}_sym")
            beta_over_r = man["topology"]["beta"] / man["realized"]["R_used"]
            row = {"name": name, "beta_over_r": beta_over_r}
            for model in self.MODELS:
                base_r = base_report.get(self.BASE_DIR[name], {}).get(model, {})
                row[f"{model}_bg_base"] = self.bg_mrr(base_r)
                sym_r = self.report(EXP / f"sym_{name}_sym_{model}_real") or {}
                row[f"{model}_bg_sym"] = self.bg_mrr(sym_r)
                row[f"{model}_sym_role"] = self.sym_mrr(sym_r)
            rows.append(row)
        rows.sort(key=lambda r: r["beta_over_r"])

        print("Q1: does the SYMMETRIC role crater at every beta, including beta=0?")
        print(f"{'family':9} {'beta/R':>7}  " + "  ".join(f"{m:>9}" for m in self.MODELS))
        for r in rows:
            vals = "  ".join(f"{r[m + '_sym_role']:9.4f}" if r[m + "_sym_role"] is not None
                              else f"{'--':>9}" for m in self.MODELS)
            print(f"{r['name']:9} {r['beta_over_r']:7.2f}  {vals}")

        print("\nQ2: does adding symmetric relations move the BACKGROUND role's own "
              "MRR (base cell vs. sym-variant, same topology/n_background)?")
        print(f"{'family':9} {'beta/R':>7}  " +
              "  ".join(f"{m + ' base':>11} {m + ' +sym':>11} {'delta':>7}" for m in self.MODELS))
        for r in rows:
            cells = []
            for m in self.MODELS:
                b, s = r[f"{m}_bg_base"], r[f"{m}_bg_sym"]
                d = (s - b) if (b is not None and s is not None) else None
                cells.append(f"{self.fmt(b):>11} {self.fmt(s):>11} {self.fmt(d, '+.4f'):>7}")
            print(f"{r['name']:9} {r['beta_over_r']:7.2f}  " + "  ".join(cells))

        print()
        for model in self.MODELS:
            pts = [(r["beta_over_r"], r[f"{model}_sym_role"]) for r in rows
                   if r[f"{model}_sym_role"] is not None]
            if len(pts) >= 4:
                rho, p = spearmanr([x for x, _ in pts], [y for _, y in pts])
                print(f"Spearman(beta/R, {model} SYMMETRIC-role MRR): "
                      f"rho={rho:+.3f} p={p:.4f}  (flat/near-zero = T5 independent of load)")
        deltas = [r["TransE_bg_sym"] - r["TransE_bg_base"] for r in rows
                  if r["TransE_bg_sym"] is not None and r["TransE_bg_base"] is not None]
        print(f"\nTransE background-role MRR shift (base -> +sym), mean={sum(deltas) / len(deltas):+.4f}, "
              f"n={len(deltas)}  (near-zero = T1's own dose-response is undisturbed by adding symmetric relations)")


class ReciprocalFactorial(DoseResponse):
    """loss x vocabulary 2x2 factorial -- does KvsAll's dense 1-N loss
    itself help TransE against cyclic closure, or is the softening
    entirely the reciprocal vocabulary (a T4-style R-rescue)? On the
    pivotal cells girth apol_k0/k3 and mono outer_f000/f050.
    """

    CELLS = [("girth_dial", "apol_k0"), ("girth_dial", "apol_k3"),
             ("mono_dial", "outer_f000"), ("mono_dial", "outer_f050")]
    # arm -> (run-dir template, uses recipmat dataset, uses the girth_/mono_
    # run-prefix naming vs the bare cell name)
    ARMS = {
        "NegSample":          ("{cell}_TransE_real", False, True),
        "1vsAll":             ("fact_{cell}_TransE_1vsall_real", False, False),
        "NegSample+recipmat": ("fact_{cell}_TransE_recipmat_real", True, False),
        "KvsAll(+recip)":     ("{cell}_TransE_kvsall_real", False, True),
    }
    RUN_PREFIX = {"apol_k0": "girth_apol_k0", "apol_k3": "girth_apol_k3",
                  "outer_f000": "mono_outer_f000", "outer_f050": "mono_outer_f050"}

    def arm_mrr(self, arm, suite, cell):
        template, recipmat, prefixed = self.ARMS[arm]
        run = EXP / template.format(cell=self.RUN_PREFIX[cell] if prefixed else cell)
        if self.report(run) is None:
            return None, None
        n_rel = sum(1 for _ in open(run / "relation_to_idx.csv")) - 1
        if not recipmat:
            return self.report(run)["MRR"], n_rel
        # recipmat: rescore on the ORIGINAL triples only, filtered against
        # the augmented graph the model was trained on
        augmented = KGS / suite / f"{cell}_recipmat" / "full_graph.txt"
        original = KGS / suite / cell / "full_graph.txt"
        metrics = Evaluator(str(run)).score(str(augmented), str(original))
        return metrics["MRR"], n_rel

    def run(self, args):
        arms = list(self.ARMS)
        print("TransE realization MRR, loss x vocabulary factorial "
              "(n_rel: 30 = original vocab, 60 = doubled)\n")
        print(f"{'cell':<12s}" + "".join(f" {a:>20s}" for a in arms))
        for suite, cell in self.CELLS:
            row = f"{cell:<12s}"
            for arm in arms:
                mrr, n_rel = self.arm_mrr(arm, suite, cell)
                row += f" {mrr:14.4f} ({n_rel:2d})" if mrr is not None else f" {'--':>20s}"
            print(row)
        print("\ncontrasts (damage = high-load cell deficit):")
        for arm in arms:
            k0, _ = self.arm_mrr(arm, "girth_dial", "apol_k0")
            k3, _ = self.arm_mrr(arm, "girth_dial", "apol_k3")
            f0, _ = self.arm_mrr(arm, "mono_dial", "outer_f000")
            f5, _ = self.arm_mrr(arm, "mono_dial", "outer_f050")
            girth = f"{k3 - k0:+.4f}" if None not in (k0, k3) else "--"
            mono = f"{f0 - f5:+.4f}" if None not in (f0, f5) else "--"
            print(f"  {arm:<20s} girth k3-k0 = {girth:>8s}   mono f000-f050 = {mono:>8s}")

        print("\nComplEx null arm (apol_k0, the no-closure control -- should "
              "recover with either factor, not just vocabulary):")
        for label, run_name, recipmat in (
                ("NegSample", "girth_apol_k0_ComplEx_real", False),
                ("1vsAll", "fact_apol_k0_ComplEx_1vsall_real", False),
                ("NegSample+recipmat", "fact_apol_k0_ComplEx_recipmat_real", True),
                ("KvsAll(+recip)", "girth_apol_k0_ComplEx_kvsall_real", False)):
            run = EXP / run_name
            if self.report(run) is None:
                print(f"  {label:<20s} --")
                continue
            n_rel = sum(1 for _ in open(run / "relation_to_idx.csv")) - 1
            if recipmat:
                augmented = KGS / "girth_dial" / "apol_k0_recipmat" / "full_graph.txt"
                original = KGS / "girth_dial" / "apol_k0" / "full_graph.txt"
                mrr = Evaluator(str(run)).score(str(augmented), str(original))["MRR"]
            else:
                mrr = self.report(run)["MRR"]
            print(f"  {label:<20s} MRR={mrr:.4f} n_rel={n_rel}")


class SeededReplicates(DoseResponse):
    """R1+R8 finalization roadmap -- aggregates the label-seed replicates
    (seeds 0,1,2) into mean +/- std, and attaches a bootstrap CI to the
    pooled Spearman(dose, MRR) per load-sweep family. Three blocks: girth
    dial, mono dial, load sweeps.
    """

    GIRTH_BASES = ("apol", "outer")
    MONO_BASES = ("apol", "outer")
    MONO_FRAC_PCTS = (0, 10, 25, 50, 75, 100)

    def add_arguments(self, ap):
        ap.add_argument("--seeds", default="0,1,2")
        ap.add_argument("--n-boot", type=int, default=2000)

    def mrr(self, run_prefix):
        report = self.report(EXP / f"{run_prefix}_TransE_real")
        return report["MRR"] if report else None

    def bg_mrr_of(self, run_prefix):
        report = self.report(EXP / f"{run_prefix}_TransE_real")
        return self.bg_mrr(report) if report else None

    @staticmethod
    def mean_std(xs):
        xs = [x for x in xs if x is not None]
        if not xs:
            return None, None, 0
        if len(xs) == 1:
            return xs[0], 0.0, 1
        return statistics.mean(xs), statistics.stdev(xs), len(xs)

    @staticmethod
    def bootstrap_spearman_ci(doses, mrrs, n_boot, seed=0):
        rng = np.random.default_rng(seed)
        doses, mrrs = np.array(doses), np.array(mrrs)
        n = len(doses)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            rho, _ = spearmanr(doses[idx], mrrs[idx])
            if not np.isnan(rho):
                boots.append(rho)
        boots.sort()
        lo = boots[int(0.025 * len(boots))]
        hi = boots[int(0.975 * len(boots))]
        return lo, hi

    def run(self, args):
        seeds = [int(s) for s in args.seeds.split(",")]

        print("=== 1. girth dial: TransE Train MRR mean+-std across seeds ===")
        for base in self.GIRTH_BASES:
            print(f"\n[{base}]")
            for k in range(4):
                vals = []
                for seed in seeds:
                    suffix = "" if seed == 0 else f"_s{seed}"
                    vals.append(self.mrr(f"girth_{base}_k{k}{suffix}"))
                m, s, n = self.mean_std(vals)
                if m is None:
                    continue
                print(f"  k={k}: {m:.4f} +- {s:.4f} (n={n})")

        print("\n=== 2. mono dial: TransE background MRR mean+-std across seeds "
              "(bucketed by requested frac) ===")
        for base in self.MONO_BASES:
            print(f"\n[{base}]")
            for pct in self.MONO_FRAC_PCTS:
                vals = []
                for seed in seeds:
                    suffix = "" if seed == 0 else f"_s{seed}"
                    v = self.bg_mrr_of(f"mono_{base}_f{pct:03d}{suffix}")
                    if v is not None:
                        vals.append(v)
                m, s, n = self.mean_std(vals)
                if m is None:
                    continue
                print(f"  f={pct / 100:.2f}: {m:.4f} +- {s:.4f} (n={n})")

        print(f"\n=== 3. load sweeps: per-seed Spearman(dose, MRR) + "
              f"{args.n_boot}-sample bootstrap 95% CI ===")
        for tag in LOAD_TAGS:
            base = KGS / f"load_sweep_{tag}"
            if not base.exists():
                continue
            per_seed_rho = []
            pooled_dose, pooled_mrr = [], []
            for seed in seeds:
                suffix = "" if seed == 0 else f"_s{seed}"
                doses, mrrs = [], []
                for d in sorted(base.glob(f"nbg*{suffix}")):
                    if suffix == "" and "_s" in d.name:
                        continue
                    if suffix and not d.name.endswith(suffix):
                        continue
                    man = self.manifest(d)
                    v = self.mrr(f"load_sweep_{tag}_{d.name}")
                    if v is None:
                        continue
                    doses.append(man["topology"]["beta"] / man["realized"]["R_used"])
                    mrrs.append(v)
                if len(doses) >= 4:
                    rho, _ = spearmanr(doses, mrrs)
                    per_seed_rho.append(rho)
                    pooled_dose += doses
                    pooled_mrr += mrrs
            if not per_seed_rho:
                continue
            m, s, n = self.mean_std(per_seed_rho)
            lo, hi = (self.bootstrap_spearman_ci(pooled_dose, pooled_mrr, args.n_boot)
                      if len(pooled_dose) >= 8 else (None, None))
            ci = f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else "n/a"
            print(f"  {tag}: per-seed rho = {m:+.3f} +- {s:.3f} (n_seeds={n}), "
                  f"pooled bootstrap 95% CI = {ci} (n_points={len(pooled_dose)})")


ANALYSES = {
    "girth-dial": GirthDial,
    "girth-dims": GirthDims,
    "mono-dial": MonoDial,
    "parity-dial": ParityDial,
    "zipf-dial": ZipfDial,
    "cf-sweep": CfSweep,
    "load-sweep": LoadSweep,
    "load-sweep-seeds": LoadSweepSeeds,
    "l2-dial": L2Dial,
    "sym-variant": SymVariant,
    "reciprocal-factorial": ReciprocalFactorial,
    "seeded-replicates": SeededReplicates,
}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="analysis", required=True)
    instances = {}
    for name, cls in ANALYSES.items():
        inst = cls()
        instances[name] = inst
        doc = (cls.__doc__ or "").strip().splitlines()
        p = sub.add_parser(name, help=doc[0] if doc else "")
        inst.add_arguments(p)
    args = ap.parse_args()
    instances[args.analysis].run(args)


if __name__ == "__main__":
    main()
