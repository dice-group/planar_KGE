#!/usr/bin/env python3
"""figures.py -- every docs/figures/*.png+pdf renderer in one place: the
paper's main figure set (fig1-fig8) plus every companion figure built
alongside it (KvsAll/nr=50 dose-response variants, the realization
heatmap, the girth-dial dimension sweep, the negative-sampling coverage
ladder).

  fig1_load_response    dose-response: Train MRR vs beta/R on all seven
                        load-sweep families (TransE/ComplEx/RotatE),
                        small multiples -- the existence/specificity figure.
  fig1_kvsall           KvsAll companion to fig1: does the dose-response
                        shape survive dense scoring (thinned to 5 points/family)?
  fig1_nr50             fig1 at neg_ratio=50/e=300, extended to 5 models.
  fig2_dose_candidates  beta/R vs L_2 as the abscissa, cell-level -- the
                        formula figure.
  fig3_girth_dial       MRR vs subdivision depth k at fixed beta/R.
  fig4_mono_dial        MRR vs realized monochromatic-cycle fraction (T1b).
  fig5_hubstar          hubstar vs apol: coincidence vs closure.
  fig6_capacity         TransE H@1 under KvsAll across a dim/epoch escalation.
  fig7_sampler          reflexive-sampler dumbbell, all 6 models, apol nr=10.
  fig8_sampler_heatmap  the same gain, all 8 cells x 6 models, as a heatmap.
  fig9_realization_heatmap   Train MRR/H@1 heatmap, NegSample, 7-8 families x
                        6 models.
  fig10_negratio_ladder the negative-sampling coverage ladder on apol_k0 TransE.
  fig11_girth_dims      NegSample capacity companion to fig6: MRR vs
                        embedding dim on the girth dial.

Usage:
    .venv/bin/python src/evaluation/figures.py all [--skip-l2]   # fig1..fig8
    .venv/bin/python src/evaluation/figures.py fig9 --include-hubstar
    .venv/bin/python src/evaluation/figures.py <fig-name> [--help]

Figures: fig1, fig1-kvsall, fig1-nr50, fig2, fig3, fig4, fig5, fig6, fig7,
fig8, fig9, fig10, fig11, all.
"""
import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, TwoSlopeNorm
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

from build_story_tables import cycle_features  # noqa: E402
from evaluation import ExpDir  # noqa: E402

KGS = ROOT / "KGs" / "synthetic_planar"
EXP = ExpDir(ROOT / "Experiments")
FIGS = ROOT / "docs" / "figures"

# fixed model -> color assignment (validated categorical palette; never
# reassigned across figures)
C = {"TransE": "#2a78d6", "DistMult": "#008300", "ComplEx": "#e87ba4",
     "RotatE": "#eda100", "highlight": "#eb6834",
     "MuRE": "#1baf7a", "TransH": "#4a3aa7"}
LOAD_TAGS = ("serpar", "outer", "bipart", "grid", "hubstar", "triflip", "apol")

# shared sequential ramp for the fig9-family MRR/H@1 heatmaps -- one ramp
# for both panels since MRR and Hits@1 are the same [0,1] scale.
# Plain Normalize spends 80% of the ramp on values below 0.8, but most
# bilinear/rotational-model cells cluster in [0.8, 1.0] and all look like
# the same saturated dark blue as a result; PowerNorm (y = x**GAMMA,
# smooth, no visual kink) gives that band moderately more differentiation.
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
        "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
GAMMA = 1.4

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
    "axes.titlesize": 9.5, "axes.labelsize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
})


class Figures:
    """Shared plumbing (report/load_sweep readers, save(), the heatmap
    ramp/luminance helpers) for every figure method below."""

    @staticmethod
    def report(run_dir):
        p = Path(run_dir) / "eval_report.json"
        return json.load(open(p)) if p.exists() else None

    def report_by_parts(self, prefix, model, suffix="real"):
        return self.report(EXP / f"{prefix}_{model}_{suffix}")

    def load_sweep(self, tag, model, suffix="real"):
        """[(beta/R, headline MRR, bg MRR, cell_dir)] ascending in beta/R,
        for whichever dose points this suffix actually has trained."""
        pts = []
        for d in sorted((KGS / f"load_sweep_{tag}").glob("nbg*")):
            if "_s" in d.name:
                continue
            r = self.report_by_parts(f"load_sweep_{tag}_{d.name}", model, suffix)
            if r is None:
                continue
            man = json.load(open(d / "manifest.json"))
            dose = man["topology"]["beta"] / man["realized"]["R_used"]
            pts.append((dose, r["MRR"], r["by_role"].get("background", {}).get("MRR"), d))
        return sorted(pts)

    @staticmethod
    def save(fig, name):
        FIGS.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(FIGS / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        print(f"wrote docs/figures/{name}.png/.pdf")

    @staticmethod
    def relative_luminance(rgb):
        def f(c):
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        r, g, b = (f(c) for c in rgb[:3])
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    def draw_heatmap_panel(self, ax, matrix, families, models, cmap, norm, title):
        """Shared two-panel (Hits@1 | MRR) cell renderer for the fig9 family."""
        n_rows, n_cols = len(families), len(models)
        for i, (key, label) in enumerate(families):
            y = n_rows - 1 - i
            for j, model in enumerate(models):
                val = matrix.get((key, model))
                if val is None:
                    ax.add_patch(Rectangle((j, y), 1, 1, facecolor="#e1e0d9",
                                            edgecolor="white", linewidth=2.5))
                    ax.text(j + 0.5, y + 0.5, "n/a", ha="center", va="center",
                            fontsize=13, color="#898781")
                    continue
                color = cmap(norm(val))
                ax.add_patch(Rectangle((j, y), 1, 1, facecolor=color,
                                        edgecolor="white", linewidth=2.5))
                text_color = "#0b0b0b" if self.relative_luminance(color) > 0.42 else "#ffffff"
                ax.text(j + 0.5, y + 0.5, f"{val:.3f}", ha="center", va="center",
                        fontsize=19, fontweight="bold", color=text_color)

        ax.set_xlim(0, n_cols)
        ax.set_ylim(0, n_rows)
        ax.set_aspect("auto")
        ax.set_xticks([j + 0.5 for j in range(n_cols)])
        ax.set_xticklabels(models, fontsize=21, fontweight="bold")
        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")
        ax.set_yticks([n_rows - 1 - i + 0.5 for i in range(n_rows)])
        ax.set_yticklabels([label for _, label in families], fontsize=21,
                            fontweight="bold")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        ax.text(n_cols / 2, n_rows + 1.02, title, ha="center", va="bottom",
                fontsize=23, fontweight="bold", color="#0b0b0b")

    def add_arguments(self, name, ap):
        if name == "all":
            ap.add_argument("--skip-l2", action="store_true",
                             help="skip fig2 (cycle-basis pass over every fit cell)")
        elif name == "fig9-gen":
            ap.add_argument("--results", default="paper_exp/11_generalization_load/"
                                                 "results/generalization_entailed.json",
                             help="grid written by "
                                  "src/evaluation/generalization_entailed.py")
            ap.add_argument("--models", nargs="+",
                             default=["TransE", "TransH", "RotatE", "MuRE", "ComplEx", "DistMult"])
            ap.add_argument("--include-hubstar", action="store_true",
                             help="add hubstar as an 8th row (off by default -- "
                                  "it isn't part of the beta/R ladder)")
            ap.add_argument("--panels", choices=("both", "h1", "mrr"), default="both",
                             help="which metric panels to draw (default: both)")
            ap.add_argument("--out", default="docs/figures/fig9gen_generalization_heatmap.pdf")
            ap.add_argument("--png", action="store_true",
                             help="also write a .png next to the .pdf")
        elif name == "fig9":
            ap.add_argument("--run-template", default="hardneg_{cell}_{model}_uniform_nr010_real",
                             help="Experiments/ subdir name template, {cell}/{model} "
                                  "substituted (default: the NegSample-equivalent "
                                  "'uniform' sampler-mode runs from R9(a)). Ignored "
                                  "if --base-config is set.")
            ap.add_argument("--base-config", action="store_true",
                             help="read the base-config (nr=50/e=300) default-cell "
                                  "runs instead: {suite.cell(key).dir_name}_{model}"
                                  "_nr050_e300_real. --run-template's {cell} placeholder "
                                  "is the short suite key (e.g. 'grid'), which doesn't "
                                  "match this naming (e.g. 'grid_r32_c32'), so this "
                                  "resolves each family's real directory name instead "
                                  "of string-substituting the key directly.")
            ap.add_argument("--models", nargs="+",
                             default=["TransE", "TransH", "RotatE", "MuRE", "ComplEx", "DistMult"])
            ap.add_argument("--include-hubstar", action="store_true",
                             help="add hubstar as an 8th row (off by default -- "
                                  "it isn't part of the beta/R ladder)")
            ap.add_argument("--out", default="docs/figures/fig9_realization_heatmap.pdf")
            ap.add_argument("--png", action="store_true",
                             help="also write a .png next to the .pdf")
        elif name == "fig9-paper":
            ap.add_argument("--neg-ratio", type=int, default=50, dest="neg_ratio",
                             help="which Experiments/paper/ nr0NN_e<epochs>_real "
                                  "sweep to read (default: 50)")
            ap.add_argument("--num-epochs", type=int, default=300, dest="num_epochs",
                             help="which Experiments/paper/ nr<nr>_eNNN_real "
                                  "sweep to read (default: 300)")
            ap.add_argument("--models", nargs="+",
                             default=["TransE", "TransH", "RotatE", "MuRE", "ComplEx", "DistMult"])
            ap.add_argument("--include-hubstar", action="store_true",
                             help="add hubstar as an 8th row (off by default -- "
                                  "it isn't part of the beta/R ladder)")
            ap.add_argument("--panels", choices=("both", "mrr", "h1"), default="both",
                             help="which metric panels to draw: both (default), "
                                  "or a single panel -- the paper prints MRR in the "
                                  "main text and Hits@1 in the appendix")
            ap.add_argument("--out", default=None,
                             help="default: docs/figures/fig9_paper_nr<NNN>_e<epochs>"
                                  "_realization_heatmap.pdf")
            ap.add_argument("--png", action="store_true",
                             help="also write a .png next to the .pdf")
        elif name == "fig5":
            ap.add_argument("--hubstar-suffix", default="nr050_e300_real",
                             help="Experiments/ run-dir suffix for the hubstar panel")
            ap.add_argument("--apol-suffix", default="nr050_e300_real",
                             help="Experiments/ run-dir suffix for the apol panel")
    # ---------------- fig 1: dose-response small multiples
    def fig1(self, args):
        """dose-response: Train MRR vs beta/R on all seven load-sweep
        families (TransE vs ComplEx vs RotatE), small multiples -- the
        existence/specificity figure."""
        fig, axes = plt.subplots(2, 4, figsize=(11, 4.6), sharey=True,
                                  layout="constrained")
        for ax, tag in zip(axes.flat, LOAD_TAGS):
            for model in ("TransE", "ComplEx", "RotatE"):
                pts = self.load_sweep(tag, model)
                if not pts:
                    continue
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                ax.plot(xs, ys, "-o", color=C[model], lw=1.6, ms=3.5, label=model)
            ax.set_xscale("log")
            ax.set_ylim(0.25, 1.02)
            ax.set_title(tag)
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),
                              loc="center", fontsize=10)
        for ax in axes[1, :3]:
            ax.set_xlabel(r"$\beta/|\mathcal{R}|$ (log)")
        axes[0, 3].set_xlabel(r"$\beta/|\mathcal{R}|$ (log)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Train MRR (realization)")
        self.save(fig, "fig1_load_response")

    def fig1_kvsall(self, args):
        """the KvsAll companion to fig1: same seven-facet layout, same
        TransE/ComplEx/RotatE triad, reading the `_kvsall_real` runs
        (thinned to 5 dose points/family) -- does the dose-response shape
        survive dense scoring, or does it flatten toward the ceiling?"""
        fig, axes = plt.subplots(2, 4, figsize=(11, 4.6), sharey=True,
                                  layout="constrained")
        for ax, tag in zip(axes.flat, LOAD_TAGS):
            for model in ("TransE", "ComplEx", "RotatE"):
                pts = self.load_sweep(tag, model, suffix="kvsall_real")
                if not pts:
                    continue
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                ax.plot(xs, ys, "-o", color=C[model], lw=1.6, ms=3.5, label=model)
            ax.set_xscale("log")
            ax.set_ylim(0.25, 1.02)
            ax.set_title(tag)
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),
                              loc="center", fontsize=10)
        for ax in axes[1, :3]:
            ax.set_xlabel(r"$\beta/|\mathcal{R}|$ (log)")
        axes[0, 3].set_xlabel(r"$\beta/|\mathcal{R}|$ (log)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Train MRR (realization)")
        fig.suptitle("Cyclic-load dose-response under KvsAll (dense scoring), "
                     "thinned to 5 points/family: the estimator artifact is "
                     "gone, the load-proportional shape is not", fontsize=10)
        self.save(fig, "fig1_kvsall_load_response")

    def fig1_nr50(self, args):
        """fig1's load-sweep dose-response at neg_ratio=50, epochs=300,
        extended to the full 6-model roster (TransE/TransH/RotatE/MuRE/
        ComplEx/DistMult) reading the `_nr050_e300_real` runs, at every
        dose point trained for the family (however many that is). Four
        families only (grid/bipartite/triangulation/Apollonian) -- outer and
        hubstar dropped, matching the structural-comparison set in
        docs/results.tex Sec. 5.2."""
        tags = ("grid", "bipart", "triflip", "apol")
        models = ("TransE", "TransH", "RotatE", "MuRE", "ComplEx", "DistMult")
        suffix = "nr050_e300_real"
        fig, axes = plt.subplots(2, 2, figsize=(7, 6.2), sharey=True,
                                  layout="constrained")
        for ax, tag in zip(axes.flat, tags):
            for model in models:
                pts = self.load_sweep(tag, model, suffix=suffix)
                if not pts:
                    continue
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                ax.plot(xs, ys, "-o", color=C[model], lw=1.6, ms=3.5, label=model)
            ax.set_xscale("log")
            ax.set_ylim(0.0, 1.02)
            ax.set_title(tag)
        for ax in axes[-1, :]:
            ax.set_xlabel(r"$\beta/|\mathcal{R}|$ (log)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Train MRR (realization)")
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center",
                   ncol=len(models), fontsize=9, frameon=False)
        self.save(fig, "fig1_nr50_e300_load_response")

    # ---------------- fig 2: the abscissa contest, per-relation (Table 3's fit)
    def collect_relation_points(self):
        """(suite, beta/R, L_2(r), per-relation bg MRR) for every (cell,
        relation) of the alpha-ladder fit suites -- exactly
        build_story_tables.py Table 3's point set, cached to
        docs/figures/fig2_points.json."""
        cache = FIGS / "fig2_points.json"
        if cache.exists():
            return json.load(open(cache))
        from build_story_tables import FIT_SUITES, discover_cells
        from evaluation.evaluator import Evaluator

        points = []
        for suite, cell, d, run_prefix in discover_cells():
            if suite not in FIT_SUITES:
                continue
            run_dir = EXP / f"{run_prefix}_TransE_real"
            if self.report(run_dir) is None:
                continue
            man = json.load(open(d / "manifest.json"))
            beta_over_r = man["topology"]["beta"] / man["realized"]["R_used"]
            _, _, load = cycle_features(d / "full_graph.txt")
            graph_path = str(d / "full_graph.txt")
            triples = [tuple(line.split("\t"))
                       for line in open(graph_path).read().splitlines()]
            bg = [t for t in triples if t[1].startswith("rB")]
            ev = Evaluator(str(run_dir))
            ranks = ev.per_triple_ranks(bg, graph_path)
            rr, cnt = defaultdict(float), defaultdict(int)
            for (h, r, t), rk in zip(bg, ranks):
                if rk is None:
                    continue
                rr[r] += (1 / rk[0] + 1 / rk[1]) / 2
                cnt[r] += 1
            for r in rr:
                points.append((suite, beta_over_r, load[2.0].get(r, 0.0),
                               rr[r] / cnt[r]))
            print(f"[fig2] {suite}/{cell}: {len(rr)} relations", flush=True)
        FIGS.mkdir(parents=True, exist_ok=True)
        json.dump(points, open(cache, "w"))
        return points

    def fig2(self, args):
        """beta/R vs L_2 as the abscissa, cell-level: the girth-dial cells
        sit in a vertical stack under beta/R (same dose, wildly different
        MRR) and are ordered under mean L_2 -- the formula figure."""
        points = self.collect_relation_points()
        dial_suites = ("girth", "mono")
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
        for ax, xi, xlab in ((axes[0], 1, r"$\beta/R$ (cell-level naive dose)"),
                              (axes[1], 2,
                               r"$L_2(r)=\sum_C m_C(r)/|\ell(C)|^2$ (per relation)")):
            for is_dial, color, lbl in ((False, C["TransE"], "load sweeps"),
                                        (True, C["highlight"],
                                         "designed dials (girth+mono)")):
                pts = [(p[xi], p[3]) for p in points
                       if (p[0] in dial_suites) == is_dial]
                ax.scatter([x for x, _ in pts], [y for _, y in pts], s=7,
                           c=color, alpha=0.25, linewidths=0, label=lbl, zorder=3)
            pooled = sorted((p[xi], p[3]) for p in points)
            nb = 10
            step = len(pooled) / nb
            bx, by = [], []
            for i in range(nb):
                chunk = pooled[int(i * step):int((i + 1) * step)]
                bx.append(statistics.median(x for x, _ in chunk))
                by.append(statistics.median(y for _, y in chunk))
            ax.plot(bx, by, "-", color="#0b0b0b", lw=1.8, zorder=4,
                    label="decile median")
            rho, _ = spearmanr([p[xi] for p in points], [p[3] for p in points])
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlabel(xlab)
            ax.text(0.03, 0.05, rf"pooled Spearman $\rho$ = {rho:+.3f}",
                    transform=ax.transAxes, fontsize=9)
        leg = axes[0].legend(loc="center left", fontsize=8, markerscale=2.5)
        for h in leg.legend_handles:
            h.set_alpha(1)
        axes[0].set_ylabel("TransE per-relation background MRR")
        self.save(fig, "fig2_dose_candidates")

    # ---------------- fig 3: girth dial
    def fig3(self, args):
        """MRR vs subdivision depth k at exactly fixed beta/R -- the
        designed falsifier of the naive dose."""
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        series = [("apol", "TransE", "-", (6, -14)), ("outer", "TransE", "--", (6, -5)),
                  ("tree", "TransE", ":", (6, 4)), ("apol", "ComplEx", "-", (6, -3))]
        for base, model, ls, off in series:
            xs, ys = [], []
            for k in range(4):
                r = self.report_by_parts(f"girth_{base}_k{k}", model)
                if r:
                    xs.append(k)
                    ys.append(r["MRR"])
            ax.plot(xs, ys, ls, marker="o", ms=4, lw=1.6, color=C[model])
            ax.annotate(f"{model} {base}", (xs[-1], ys[-1]),
                        textcoords="offset points", xytext=off,
                        fontsize=8, color=C[model])
        ax.set_xticks(range(4))
        ax.set_xlim(-0.15, 3.9)
        ax.set_ylim(0.35, 1.03)
        ax.set_xlabel("subdivision depth $k$  ($\\beta$, $R$, $\\beta/R$ all fixed)")
        ax.set_ylabel("Train MRR (realization)")
        self.save(fig, "fig3_girth_dial")

    # ---------------- fig 4: mono dial
    def fig4(self, args):
        """MRR vs realized monochromatic-cycle fraction (T1b concentration
        dial), three models, two bases."""
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        seen = {}
        for d in sorted((KGS / "mono_dial").glob("*_f*")):
            if "recipmat" in d.name:
                continue
            man = json.load(open(d / "manifest.json"))["realized"]
            key = (d.name.split("_")[0], man.get("n_mono_cycles", 0))
            if key in seen:      # saturated duplicates are byte-identical
                continue
            seen[key] = (d.name, man.get("mono_cycle_frac_realized", 0.0))
        for base, ls in (("outer", "-"), ("apol", "--")):
            for model in ("TransE", "DistMult", "ComplEx"):
                pts = []
                for (b, _), (cell, frac) in seen.items():
                    if b != base:
                        continue
                    r = self.report_by_parts(f"mono_{cell}", model)
                    if r:
                        pts.append((frac, r["by_role"]["background"]["MRR"]))
                pts.sort()
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls,
                            marker="o", ms=3.5, lw=1.5, color=C[model],
                            label=f"{model} ({base})")
        ax.set_ylim(0.25, 1.03)
        ax.set_xlabel("realized monochromatic-cycle fraction (T1b dose)")
        ax.set_ylabel("background Train MRR")
        ax.legend(fontsize=7.5, ncol=2, loc="lower right")
        ax.set_title("Mono-cycle dial at fixed $\\beta/R$: concentration alone\n"
                     "grades TransE damage; DistMult mildly; ComplEx flat")
        self.save(fig, "fig4_mono_dial")

    # ---------------- fig 5: hubstar vs apol, all models
    def fig5(self, args):
        """hubstar vs apol, all 6 models on one axis per panel: does the
        collapse/intermediate/immune ordering established on the main ladder
        transfer to a family built to isolate beta from hub/degree
        structure? Two rows (hubstar, apol), one column -- same portrait
        aspect as the fig9 realization heatmap -- sharing an x-axis."""
        models = ("TransE", "TransH", "RotatE", "MuRE", "DistMult", "ComplEx")
        suffix_by_tag = {"hubstar": getattr(args, "hubstar_suffix", "nr050_e300_real"),
                          "apol": getattr(args, "apol_suffix", "nr050_e300_real")}
        display_name = {"hubstar": "HubStar", "apol": "Apollonian"}
        fig = plt.figure(figsize=(6.4, 8.2))
        gs = fig.add_gridspec(2, 1, hspace=0.16)
        axes = [fig.add_subplot(gs[0, 0])]
        axes.append(fig.add_subplot(gs[1, 0], sharex=axes[0]))
        for ax, tag in zip(axes, ("hubstar", "apol")):
            for model in models:
                pts = self.load_sweep(tag, model, suffix=suffix_by_tag[tag])
                if not pts:
                    continue
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o",
                        color=C[model], lw=1.6, ms=3.5, label=model)
            ax.set_xscale("log")
            ax.set_title(display_name[tag], fontsize=13, fontweight="bold",
                        loc="center")
            ax.set_ylabel("MRR", fontsize=13, fontweight="bold")
            ax.tick_params(labelsize=10)
        axes[0].tick_params(labelbottom=False)
        axes[1].set_xlabel(r"$\beta/|\mathcal{R}|$ (log)", fontsize=13, fontweight="bold")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center",
                   bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=10,
                   frameon=False)
        self.save(fig, "fig5_hubstar")

    # ---------------- fig 6: capacity escalation (H@1, KvsAll)
    def fig6(self, args):
        """TransE H@1 under KvsAll across a 16x dim / 3x epoch escalation
        vs ComplEx/RotatE/MuRE references -- capacity/optimization cannot
        buy back the closure floor. Reads train_escalation.py's own run
        dirs (Experiments/escalation_<cell>_<model>_d<dim>_e<epochs>_real/).
        """
        def h1(cell, model, dim, epochs):
            r = self.report(EXP / f"escalation_{cell}_{model}_d{dim}_e{epochs}_real")
            return r["H@1"] if r else None

        ladder = [(32, 200), (64, 200), (128, 200), (128, 300), (32, 600), (512, 600)]
        top_dim, top_epochs = 512, 600
        panels = [("apol", "apol (full graph)"), ("grid", "grid (full graph)"),
                  ("triflip", "triflip (train split)")]
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), sharey=True)
        for ax, (cell, title) in zip(axes, panels):
            labels, vals = [], []
            for dim, ep in ladder:
                v = h1(cell, "TransE", dim, ep)
                if v is not None:
                    labels.append(f"d{dim}\ne{ep}")
                    vals.append(v)
            bars = ax.bar(labels, vals, width=0.62, color=C["TransE"])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                        ha="center", fontsize=7.5)
            for row, (model, style) in enumerate((("ComplEx", "-"), ("RotatE", "--"),
                                                   ("MuRE", ":"))):
                lo = h1(cell, model, 32, 200)
                hi = h1(cell, model, top_dim, top_epochs)
                if lo is not None and hi is not None:
                    ax.plot([-0.4, len(vals) - 0.6], [lo, lo], style,
                            color=C[model], lw=1.3, alpha=0.55)
                    ax.plot([-0.4, len(vals) - 0.6], [hi, hi], style,
                            color=C[model], lw=1.6)
                    ax.text(len(vals) - 0.6, 1.36 - row * 0.11,
                            f"{model} d512/e600: {hi:.3f}", ha="right",
                            fontsize=7.5, color=C[model])
            ax.set_ylim(0, 1.42)
            ax.set_title(title)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("H@1 (filtered, KvsAll)")
        self.save(fig, "fig6_capacity")

    # ---------------- fig 7: reflexive negative sampling (self-inclusion)
    def fig7(self, args):
        """Dumbbell per model at the default budget (neg_ratio=10, apol):
        exclude_self -> uniform -> self_only. TransE/TransH (closure-
        constrained) move substantially; RotatE (bounded) moves less;
        MuRE (affine escape) and the bilinear nulls do not move."""
        def mrr(run):
            r = self.report(EXP / run)
            return r["MRR"] if r else None

        models = ("TransE", "TransH", "RotatE", "MuRE", "ComplEx", "DistMult")
        modes = ("exclude_self", "uniform", "self_only")
        vals = {}
        for m in models:
            for mode in modes:
                vals[(m, mode)] = mrr(f"hardneg_apol_{m}_{mode}_nr010_real")

        mode_style = {"exclude_self": ("#c3c2b7", "0% self (exact exclusion)"),
                      "uniform": ("#52514e", "uniform (self by chance, ~1%)"),
                      "self_only": (C["TransE"], "self guaranteed (1 of 10 slots)")}
        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        ys = range(len(models))
        for y, m in zip(ys, models):
            xs = [vals[(m, mode)] for mode in modes]
            ax.plot([min(xs), max(xs)], [y, y], "-", color="#e6e5e0", lw=2, zorder=1)
            for mode in modes:
                col, lbl = mode_style[mode]
                ax.scatter(vals[(m, mode)], y, s=52, color=col, zorder=3,
                           label=lbl if y == 0 else None)
            gain = vals[(m, "self_only")] - vals[(m, "uniform")]
            ax.annotate(f"{gain:+.2f}", (max(xs) + 0.015, y), va="center",
                        fontsize=8.5, color=C["TransE"] if gain > 0.05 else "#52514e")
        ax.set_yticks(list(ys), models)
        ax.invert_yaxis()
        ax.set_xlim(0.1, 1.02)
        ax.set_xlabel("Train MRR (realization, apol, NegSample nr=10, d=32)")
        ax.grid(axis="y", visible=False)
        ax.legend(loc="upper left", fontsize=7.5)
        ax.set_title("Reflexive negative sampling at the default budget, all six "
                     "models: same 10\nnegatives, one slot guaranteed to the "
                     "query's own entity")
        self.save(fig, "fig7_sampler")

    # ---------------- fig 8: reflexive-sampler gap heatmap, all cells x all models
    def fig8(self, args):
        """8 default cells x 6 models, self_only-minus-uniform MRR gap.
        Diverging scale: blue = the sampler helps, red = it costs a
        little (the bilinear-null signature), gray = no effect."""
        cells8 = ("tree", "outer", "serpar", "grid", "triflip", "apol",
                  "bipart", "hubstar")
        models6 = ("TransE", "TransH", "RotatE", "MuRE", "ComplEx", "DistMult")

        def mrr(cell, model, mode):
            r = self.report(EXP / f"hardneg_{cell}_{model}_{mode}_nr010_real")
            return r["MRR"] if r else None

        gaps = []
        for cell in cells8:
            row = []
            for model in models6:
                u, s = mrr(cell, model, "uniform"), mrr(cell, model, "self_only")
                row.append((s - u) if (u is not None and s is not None) else float("nan"))
            gaps.append(row)

        cmap = LinearSegmentedColormap.from_list("gap", ["#e34948", "#f0efec", "#2a78d6"])
        norm = TwoSlopeNorm(vmin=-0.15, vcenter=0.0, vmax=0.40)

        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        im = ax.imshow(gaps, cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(range(len(models6)), models6)
        ax.set_yticks(range(len(cells8)), cells8)
        for i, row in enumerate(gaps):
            for j, v in enumerate(row):
                if v != v:  # nan
                    continue
                txt_color = "#0b0b0b" if abs(v) < 0.22 else "#ffffff"
                ax.text(j, i, f"{v:+.3f}", ha="center", va="center",
                        fontsize=8.5, color=txt_color)
        ax.set_xticks([x - 0.5 for x in range(1, len(models6))], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(cells8))], minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="minor", length=0)
        cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
        cbar.set_label("self_only $-$ uniform (Train MRR)")
        ax.set_title("Reflexive-sampler gain, all 8 default cells x 6 models "
                     "(nr=10, d=32): TransE/TransH gain most, RotatE gains "
                     "less, MuRE is null, ComplEx/DistMult pay a small cost",
                     fontsize=9.5, wrap=True)
        self.save(fig, "fig8_sampler_heatmap")

    # ---------------- fig 9: realization heatmap (NegSample)
    def fig9(self, args):
        """Train MRR/H@1 heatmap for the realization protocol, one cell
        per (family, model): sequential-blue ramp, two-panel (Hits@1 | MRR)
        stacked layout, luminance-based text contrast."""
        from patternkg import suite  # used by --base-config to resolve each family's dir_name

        all_families = [
            ("tree", "Tree"), ("serpar", "Series-parallel"), ("outer", "Outerplanar"),
            ("bipart", "Bipartite"), ("grid", "Grid"), ("triflip", "Flip-triangulation"),
            ("apol", "Apollonian"), ("hubstar", "HubStar"),
        ]
        families = [f for f in all_families if f[0] != "hubstar" or args.include_hubstar]

        mrr, h1, missing = {}, {}, []
        for key, _ in families:
            for model in args.models:
                if args.base_config:
                    dir_name = suite.cell(key).dir_name
                    run_dir = f"{dir_name}_{model}_nr050_e300_real"
                else:
                    run_dir = args.run_template.format(cell=key, model=model)
                r = self.report(EXP / run_dir)
                if r is not None:
                    mrr[(key, model)] = r["MRR"]
                    h1[(key, model)] = r["H@1"]
                else:
                    missing.append(str(EXP / run_dir))
        for p in missing:
            print(f"  !! missing {p}, cell left blank")

        plt.rcParams["pdf.fonttype"] = 42
        plt.rcParams["ps.fonttype"] = 42
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

        cmap = LinearSegmentedColormap.from_list("mrr_h1", RAMP, N=256)
        norm = PowerNorm(gamma=GAMMA, vmin=0.0, vmax=1.0)

        n_rows, n_cols = len(families), len(args.models)
        fig_w = 1.62 * n_cols + 2.8
        fig_h = 2.55 * n_rows + 1.6
        fig = plt.figure(figsize=(fig_w, fig_h))
        gs = fig.add_gridspec(2, 1, height_ratios=[n_rows, n_rows], hspace=0.34)
        ax_h1 = fig.add_subplot(gs[0, 0])
        ax_mrr = fig.add_subplot(gs[1, 0])

        self.draw_heatmap_panel(ax_h1, h1, families, args.models, cmap, norm, "Hits@1")
        self.draw_heatmap_panel(ax_mrr, mrr, families, args.models, cmap, norm, "MRR")

        fig.canvas.draw()
        mrr_pos = ax_mrr.get_position()
        cbar_gap = 0.55 / fig_h
        cbar_h = 0.30 / fig_h
        cax = fig.add_axes([mrr_pos.x0, mrr_pos.y0 - cbar_gap - cbar_h,
                            mrr_pos.width, cbar_h])

        sm = ScalarMappable(norm=norm, cmap=cmap)
        cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(length=0, labelsize=20)
        for tick_label in cbar.ax.get_xticklabels():
            tick_label.set_fontweight("bold")

        out = ROOT / args.out
        os.makedirs(out.parent, exist_ok=True)
        fig.savefig(out, format="pdf", bbox_inches="tight")
        print(f"wrote {out}")
        if args.png:
            png_out = out.with_suffix(".png")
            fig.savefig(png_out, format="png", dpi=200, bbox_inches="tight")
            print(f"wrote {png_out}")

    # ---------------- fig 9 generalization variant: held-out, entailed slice
    def fig9_gen(self, args):
        """Held-out MRR/H@1 heatmap on the entailed slice, one cell per
        (family, model), seed-averaged: the generalization counterpart of
        fig9, read from the grid generalization_entailed.py writes rather
        than from eval_report.json, since the slice is scored per triple."""
        grid = json.load(open(ROOT / args.results))["grid"]

        families = [(k, v["label"]) for k, v in grid.items()
                    if args.include_hubstar or not k.startswith("hubstar")]

        mrr, h1 = {}, {}
        for key, _ in families:
            for model in args.models:
                rec = grid[key].get(model)
                if rec is None:
                    print(f"  !! missing {key}/{model}, cell left blank")
                    continue
                mrr[(key, model)] = rec["MRR"]["mean"]
                h1[(key, model)] = rec["H@1"]["mean"]

        plt.rcParams["pdf.fonttype"] = 42
        plt.rcParams["ps.fonttype"] = 42
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

        cmap = LinearSegmentedColormap.from_list("mrr_h1", RAMP, N=256)
        norm = PowerNorm(gamma=GAMMA, vmin=0.0, vmax=1.0)

        panels = [("Held-out Hits@1", h1)] if args.panels == "h1" else \
                 [("Held-out MRR", mrr)] if args.panels == "mrr" else \
                 [("Held-out Hits@1", h1), ("Held-out MRR", mrr)]

        n_rows, n_cols = len(families), len(args.models)
        fig_w = 1.62 * n_cols + 2.8
        fig_h = 2.55 * n_rows * len(panels) / 2 + 1.6
        fig = plt.figure(figsize=(fig_w, fig_h))
        gs = fig.add_gridspec(len(panels), 1,
                              height_ratios=[n_rows] * len(panels), hspace=0.34)
        axes = [fig.add_subplot(gs[i, 0]) for i in range(len(panels))]
        for ax, (title, matrix) in zip(axes, panels):
            self.draw_heatmap_panel(ax, matrix, families, args.models, cmap,
                                    norm, title)

        fig.canvas.draw()
        mrr_pos = axes[-1].get_position()
        cbar_gap = 0.55 / fig_h
        cbar_h = 0.30 / fig_h
        cax = fig.add_axes([mrr_pos.x0, mrr_pos.y0 - cbar_gap - cbar_h,
                            mrr_pos.width, cbar_h])

        sm = ScalarMappable(norm=norm, cmap=cmap)
        cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(length=0, labelsize=20)
        for tick_label in cbar.ax.get_xticklabels():
            tick_label.set_fontweight("bold")

        out = ROOT / args.out
        os.makedirs(out.parent, exist_ok=True)
        fig.savefig(out, format="pdf", bbox_inches="tight")
        print(f"wrote {out}")
        if args.png:
            png_out = out.with_suffix(".png")
            fig.savefig(png_out, format="png", dpi=200, bbox_inches="tight")
            print(f"wrote {png_out}")

    # ---------------- fig 9 paper variant: seed-averaged heatmap over Experiments/paper/
    def fig9_paper(self, args):
        """Train MRR/H@1 heatmap, same visual design as fig9, but reading
        Experiments/paper/<dir_name>_<model>_seed*_nr0{neg_ratio:02d}_e{num_epochs}_real/
        and averaging MRR/H@1 across every seed directory found per
        (cell, model) -- the multi-seed counterpart of fig9's single-run
        --base-config mode, parameterized over the 4 (neg_ratio, num_epochs)
        combinations this project's seed sweeps were trained at."""
        from patternkg import suite

        all_families = [
            ("tree", "Tree"), ("serpar", "Series-parallel"), ("outer", "Outerplanar"),
            ("bipart", "Bipartite"), ("grid", "Grid"), ("triflip", "Flip-triangulation"),
            ("apol", "Apollonian"), ("hubstar", "HubStar"),
        ]
        families = [f for f in all_families if f[0] != "hubstar" or args.include_hubstar]

        mrr, h1, n_seeds, missing = {}, {}, {}, []
        suffix = f"_nr{args.neg_ratio:03d}_e{args.num_epochs}_real"
        for key, _ in families:
            dir_name = suite.cell(key).dir_name
            for model in args.models:
                pattern = f"{dir_name}_{model}_seed*{suffix}"
                mrrs, h1s = [], []
                for run_dir in EXP.glob(pattern):
                    r = self.report(run_dir)
                    if r is not None:
                        mrrs.append(r["MRR"])
                        h1s.append(r["H@1"])
                if mrrs:
                    mrr[(key, model)] = sum(mrrs) / len(mrrs)
                    h1[(key, model)] = sum(h1s) / len(h1s)
                    n_seeds[(key, model)] = len(mrrs)
                else:
                    missing.append(f"{dir_name}_{model}{suffix} (pattern {pattern})")
        for p in missing:
            print(f"  !! missing {p}, cell left blank")
        if n_seeds:
            counts = sorted(set(n_seeds.values()))
            print(f"  seeds averaged per cell: {counts} "
                  f"({len(n_seeds)}/{len(families) * len(args.models)} cells found)")

        plt.rcParams["pdf.fonttype"] = 42
        plt.rcParams["ps.fonttype"] = 42
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

        cmap = LinearSegmentedColormap.from_list("mrr_h1", RAMP, N=256)
        norm = PowerNorm(gamma=GAMMA, vmin=0.0, vmax=1.0)

        panels = [("Hits@1", h1), ("MRR", mrr)]
        if args.panels == "mrr":
            panels = [("MRR", mrr)]
        elif args.panels == "h1":
            panels = [("Hits@1", h1)]

        n_rows, n_cols = len(families), len(args.models)
        fig_w = 1.62 * n_cols + 2.8
        fig_h = 2.55 * n_rows * len(panels) / 2 + 1.6
        fig = plt.figure(figsize=(fig_w, fig_h))
        gs = fig.add_gridspec(len(panels), 1,
                              height_ratios=[n_rows] * len(panels), hspace=0.34)
        axes = [fig.add_subplot(gs[i, 0]) for i in range(len(panels))]
        for ax, (title, data) in zip(axes, panels):
            self.draw_heatmap_panel(ax, data, families, args.models, cmap, norm, title)

        fig.canvas.draw()
        mrr_pos = axes[-1].get_position()
        cbar_gap = 0.55 / fig_h
        cbar_h = 0.30 / fig_h
        cax = fig.add_axes([mrr_pos.x0, mrr_pos.y0 - cbar_gap - cbar_h,
                            mrr_pos.width, cbar_h])

        sm = ScalarMappable(norm=norm, cmap=cmap)
        cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(length=0, labelsize=20)
        for tick_label in cbar.ax.get_xticklabels():
            tick_label.set_fontweight("bold")

        suffix = "" if args.panels == "both" else f"_{args.panels}"
        default_out = (f"docs/figures/fig9_paper_nr{args.neg_ratio:03d}"
                      f"_e{args.num_epochs}_realization_heatmap{suffix}.pdf")
        out = ROOT / (args.out or default_out)
        os.makedirs(out.parent, exist_ok=True)
        fig.savefig(out, format="pdf", bbox_inches="tight")
        print(f"wrote {out}")
        if args.png:
            png_out = out.with_suffix(".png")
            fig.savefig(png_out, format="png", dpi=200, bbox_inches="tight")
            print(f"wrote {png_out}")

    # ---------------- fig 10: negative-sampling coverage ladder
    def fig10(self, args):
        """the negative-sampling coverage ladder on apol_k0 TransE: MRR vs
        neg_ratio (log x), four trained-sampler curves (uniform,
        exclude_self, self_only, hybrid) plus the 1vsAll/KvsAll dense-
        scoring reference lines -- dense scoring is a *point* on this
        ladder, not a different regime."""
        mode_style = {
            "uniform":      dict(color="#2a78d6", marker="o", label="uniform (plain NegSample)"),
            "exclude_self": dict(color="#9aa3ab", marker="v", label="exclude_self (self exactly removed)"),
            "self_only":    dict(color="#1baf7a", marker="s", label="self_only (reflexive slot guaranteed)"),
            "hybrid":       dict(color="#eda100", marker="D", label="hybrid (reflexive + cycle pool)"),
        }

        def mrr(run_dir_name):
            r = self.report(EXP / run_dir_name)
            return r["MRR"] if r else None

        curves = {m: {} for m in mode_style}
        for d in EXP.glob("covsweep_apol_k0_TransE_nr*_real"):
            nr = int(d.name.split("_nr")[1].split("_")[0])
            v = mrr(d.name)
            if v is not None:
                curves["uniform"][nr] = v
        for d in EXP.glob("hardneg_apol_k0_TransE_*_nr*_real"):
            rest = d.name[len("hardneg_apol_k0_TransE_"):]
            if "_adv" in rest:
                continue
            mode, _, tail = rest.rpartition("_nr")
            nr = int(tail.split("_")[0])
            if mode not in curves:
                continue
            v = mrr(d.name)
            if v is None:
                continue
            if mode == "uniform" and nr in curves["uniform"]:
                continue
            curves[mode][nr] = v
        refs = {"1vsAll": mrr("fact_apol_k0_TransE_1vsall_real"),
                "KvsAll": mrr("girth_apol_k0_TransE_kvsall_real")}

        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        for mode, style in mode_style.items():
            pts = sorted(curves[mode].items())
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, ms=4.5, lw=1.6, **style)
        for name, v, c in ((f"1vsAll ({refs['1vsAll']:.2f})", refs["1vsAll"], "#c65d5d"),
                           (f"KvsAll ({refs['KvsAll']:.2f})", refs["KvsAll"], "#8a4ea6")):
            if v is not None:
                ax.axhline(v, color=c, lw=1.1, ls="--", alpha=0.8)
                ax.text(10.5, v + 0.006, name, color=c, fontsize=8, va="bottom")
        ax.set_xscale("log")
        ax.set_xticks([10, 30, 100, 300, 990])
        ax.set_xticklabels(["10", "30", "100", "300", "990"])
        ax.set_xlabel("neg_ratio (log)")
        ax.set_ylabel("Train MRR (realization)")
        ax.set_ylim(0.30, 0.90)
        sec = ax.secondary_xaxis("top", functions=(lambda k: k, lambda k: k))
        sec.set_xticks([10, 100, 990])
        sec.set_xticklabels(["1%", "10%", "99%"])
        sec.set_xlabel("per-step candidate coverage k/n (Lem 2)", fontsize=8)
        ax.legend(loc="lower right", fontsize=7.5)
        fig.tight_layout()
        FIGS.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(FIGS / f"fig10_negratio_ladder.{ext}")
        print("wrote", FIGS / "fig10_negratio_ladder.png")
        for mode in mode_style:
            print(f"  {mode:12s}", sorted(curves[mode].items()))
        print("  refs", refs)

    # ---------------- fig 11: girth-dial dimension sweep (NegSample)
    def fig11(self, args):
        """the NegSample-side capacity plot: MRR vs embedding dim (log2
        x), girth-dial apol cells (beta/R=62.3 at every point) -- TransE
        k=0 FLAT across d=16..256 (closure fingerprint) vs ComplEx k=0
        rising 0.37->0.99 (capacity fingerprint), on the same cells."""
        dims = (16, 32, 64, 128, 256)
        series = [
            ("TransE", 0, dict(color="#2a78d6", marker="o", lw=1.8,
                                label="TransE k=0 (closure: flat)")),
            ("TransE", 1, dict(color="#7fb0e8", marker="o", lw=1.4, ls="--",
                                label="TransE k=1")),
            ("TransE", 3, dict(color="#bcd4f2", marker="o", lw=1.4, ls="--",
                                label="TransE k=3 (girth-cured)")),
            ("ComplEx", 0, dict(color="#e87ba4", marker="s", lw=1.8,
                                 label="ComplEx k=0 (capacity: recovers)")),
        ]

        def run_dir(k, model, dim):
            if dim == 32:  # round-1 naming had no _d32 suffix
                return EXP / f"girth_apol_k{k}_{model}_real"
            return EXP / f"girth_apol_k{k}_{model}_d{dim}_real"

        fig, ax = plt.subplots(figsize=(5.0, 3.4))
        for model, k, style in series:
            xs, ys = [], []
            for d in dims:
                r = self.report(run_dir(k, model, d))
                if r is not None:
                    xs.append(d)
                    ys.append(r["MRR"])
            if xs:
                ax.plot(xs, ys, ms=4.5, **style)
                print(f"  {model} k={k}:", [f"{d}:{v:.3f}" for d, v in zip(xs, ys)])
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims)
        ax.set_xticklabels([str(d) for d in dims])
        ax.set_xlabel("embedding dim (log2)")
        ax.set_ylabel("Train MRR (realization)")
        ax.set_title("girth-dial apol, NegSample nr=10/e=200 (β/R=62.3 everywhere)")
        ax.set_ylim(0.0, 1.05)
        ax.annotate("fixed-lr sag at d>=128\n(optimization, not closure;\n"
                    "k-ordering never inverts)", xy=(256, 0.756),
                    xytext=(70, 0.52), fontsize=7.5, color="#555",
                    arrowprops=dict(arrowstyle="->", color="#999", lw=0.8))
        ax.legend(loc="lower left", fontsize=7.5)
        fig.tight_layout()
        FIGS.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(FIGS / f"fig11_girth_dims_negsample.{ext}")
        print("wrote", FIGS / "fig11_girth_dims_negsample.png")

    # ---------------- all: the paper's story order
    def all(self, args):
        """runs fig1..fig8 in story order; pass --skip-l2 to skip fig2's
        cycle-basis pass."""
        self.fig1(args)
        if not args.skip_l2:
            self.fig2(args)
        self.fig3(args)
        self.fig4(args)
        self.fig5(args)
        self.fig6(args)
        self.fig7(args)
        self.fig8(args)


FIGURE_NAMES = ("fig1", "fig1-kvsall", "fig1-nr50", "fig2", "fig3", "fig4",
                "fig5", "fig6", "fig7", "fig8", "fig9", "fig9-gen", "fig9-paper",
                "fig10", "fig11", "all")

# CLI subcommand name -> bound-method name (dashes/case differ from Python
# identifiers for a couple of entries)
_METHOD = {
    "fig1-kvsall": "fig1_kvsall", "fig1-nr50": "fig1_nr50",
    "fig9-gen": "fig9_gen", "fig9-paper": "fig9_paper",
}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="figure", required=True)
    figures = Figures()
    for name in FIGURE_NAMES:
        doc = (getattr(figures, _METHOD.get(name, name)).__doc__ or "").strip().splitlines()
        p = sub.add_parser(name, help=doc[0] if doc else "")
        figures.add_arguments(name, p)
    args = ap.parse_args()
    method = getattr(figures, _METHOD.get(args.figure, args.figure))
    method(args)


if __name__ == "__main__":
    main()
