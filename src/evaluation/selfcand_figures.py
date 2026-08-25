#!/usr/bin/env python3
"""selfcand_figures.py -- rebuild of fig_f4d_synthetic_beatenbyself at the
project's actual default config.

The original docs/results_figures/fig_f4d_synthetic_beatenbyself.pdf has no
generating script in this repo, and its bars don't reproduce from the
hardneg_*_uniform_nr010_real checkpoints still on disk (dim=32, epochs=200,
neg_ratio=10 -- the old R9(a) hard-negative-sampler baseline, not this
project's default). Those nr010/e200 runs have been archived to
Experiments/_archived_nr010_e200/ (fig7_sampler/fig8_sampler_heatmap, the
only other consumers, are retired). This script trains fresh at the default
config (dim=32, epochs=300, neg_ratio=50, NegSample, seed=0 --
train_realkg_base.py's "base config", matching capacity/cities/hubstar/
symsplit) and rebuilds the figure from those checkpoints via
mechanism_probes.SelfCandidateRanks.analyze(), so every bar traces to a run
on disk.

Enqueue the 18 runs (3 families x 6 models) via the dispatcher:
    .venv/bin/python src/patternkg/dispatch/expand.py --json '{
      "name": "selfcand_base",
      "dataset": ["KGs/synthetic_planar/apol_n1000",
                  "KGs/synthetic_planar/grid_r32_c32",
                  "KGs/synthetic_planar/triflip_n1000_fpe10"],
      "model": ["TransE","TransH","RotatE","MuRE","DistMult","ComplEx"],
      "protocol": "realization", "dim": 32, "epochs": 300, "neg_ratio": 50,
      "scoring": "NegSample", "seed": 0, "priority": 3}'

Then render:
    .venv/bin/python src/evaluation/selfcand_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))

from mechanism_probes import SelfCandidateRanks  # noqa: E402

KGS = ROOT / "KGs" / "synthetic_planar"
EXP = ROOT / "Experiments" / "selfcand_base"
FIGS = ROOT / "docs" / "results_figures"

DATASET = {"tree": "tree_n1000", "apol": "apol_n1000", "grid": "grid_r32_c32",
           "triflip": "triflip_n1000_fpe10"}
FAMILIES = ("tree", "apol", "grid", "triflip")
# The three cyclic families alone. plot_dotplot's colour guarantee is an
# ALL-PAIRS one, which only the first three categorical slots clear, so that
# figure stays on this subset while the paper figure carries the tree.
CYCLIC = ("apol", "grid", "triflip")
MODELS = ("TransE", "TransH", "RotatE", "MuRE", "DistMult", "ComplEx")
HOLONOMY = {"TransE": "collapse", "TransH": "collapse", "RotatE": "bounded",
            "MuRE": "escape", "DistMult": "immune", "ComplEx": "immune"}
CLASS_COLOR = {"collapse": "#e34948", "bounded": "#eda100",
               "escape": "#1baf7a", "immune": "#2a78d6"}
FAMILY_HATCH = {"tree": "\\\\", "apol": "", "grid": "//", "triflip": "..."}
# same fixed model -> color assignment as src/evaluation/figures.py's
# realization heatmap (the project's one standing model palette, so a
# reader who's seen that figure recognizes "TransE = blue" here too) --
# no holonomy-class color layer in this version.
MODEL_COLOR = {"TransE": "#2a78d6", "DistMult": "#008300", "ComplEx": "#e87ba4",
              "RotatE": "#eda100", "MuRE": "#1baf7a", "TransH": "#4a3aa7"}
# validated 3-slot categorical palette (dataviz skill, palette.md): first
# three slots (blue/orange/aqua) clear all-pairs CVD + normal-vision floors
# in both modes -- safe for a 3-series scatter/dot chart, unlike the full 8.
FAMILY_COLOR = {"apol": "#2a78d6", "grid": "#eb6834", "triflip": "#1baf7a",
                "tree": "#e87ba4"}
FAMILY_FULLNAME = {"tree": "Tree ($\\beta$=0)", "apol": "Apollonian", "grid": "Grid",
                   "triflip": "Flip-triangulation"}
LOW_N_THRESHOLD = 30  # below this many "beaten" events, flag the ratio as noisy

# 4th categorical slot for the combined synthetic+real plot -- still the
# validated 8-hue order's next step (adjacent-pair gate, not all-pairs,
# governs a line chart), so apol/grid/triflip/WN18RR stays CVD-safe.
# tree takes categorical slot 5 (magenta). Validated on the ADJACENT pairlist
# in the plotted order tree/apol/grid/triflip/WN18RR: worst adjacent CVD
# delta-E 9.1 (protan), worst adjacent normal-vision 22.9 -- both above the
# gates. Three hues sit under 3:1 against the surface, so the figure keeps its
# legend and the prose states the rates.
DATASET_COLOR = {**FAMILY_COLOR, "WN18RR": "#eda100"}
# a deeper blue (sequential-ramp step 550, palette.md) for the WN18RR-only
# bar chart -- distinct from apol's "#2a78d6" without reintroducing the
# yellow used when WN18RR shares an axis with the 3 synthetic families.
WN18RR_STANDALONE_COLOR = "#1c5cab"
WN18RR_JSON = {"NegSample": ("ns50", "-"), "KvsAll": ("kva", "--")}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})


def collect(seeds=(0, 1, 2, 3, 4)):
    """(family, model) -> analyze() dict averaged over every trained seed.

    Every field analyze() returns is a per-query rate, so the seed mean is
    the quantity the paper reports; the standard deviation of each field is
    carried alongside under "sd:<field>" and "n_seeds", which the bar plots
    draw as error bars. Passing a single int keeps the old single-seed
    behaviour.
    """
    if isinstance(seeds, int):
        seeds = (seeds,)
    out = {}
    for fam in FAMILIES:
        graph = KGS / DATASET[fam] / "full_graph.txt"
        if not graph.exists():
            continue
        for model in MODELS:
            per_seed = []
            for seed in seeds:
                run_dir = EXP / (f"selfcand_base__{DATASET[fam]}_{model}"
                                  f"_ns50_d32_e300_s{seed}_real")
                if not run_dir.is_dir() or not (run_dir / "eval_report.json").exists():
                    continue
                per_seed.append(SelfCandidateRanks.analyze(str(run_dir), str(graph)))
            if not per_seed:
                continue
            keys = per_seed[0].keys()
            agg = {k: float(np.mean([d[k] for d in per_seed])) for k in keys}
            agg.update({f"sd:{k}": float(np.std([d[k] for d in per_seed], ddof=1))
                        if len(per_seed) > 1 else 0.0 for k in keys})
            agg["n_seeds"] = len(per_seed)
            out[(fam, model)] = agg
    return out


def main(results=None):
    if results is None:
        results = collect()
    missing = [(f, m) for f in FAMILIES for m in MODELS if (f, m) not in results]
    if missing:
        print(f"missing {len(missing)}/{len(FAMILIES) * len(MODELS)} runs "
              f"(not yet trained): {missing}")
    if not results:
        sys.exit("no trained selfcand_base runs found yet -- nothing to plot")

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    n_fam = len(FAMILIES)
    width = 0.8 / n_fam
    x = np.arange(len(MODELS))
    for fi, fam in enumerate(FAMILIES):
        xs = x + (fi - (n_fam - 1) / 2) * width
        vals = [results.get((fam, m), {}).get("P(beaten by self | beaten)", np.nan)
                for m in MODELS]
        colors = [CLASS_COLOR[HOLONOMY[m]] for m in MODELS]
        ax.bar(xs, vals, width=width * 0.92, color=colors,
               hatch=FAMILY_HATCH[fam], edgecolor="white", linewidth=0.8)
    ax.set_xticks(x, MODELS)
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("P(beaten by self | beaten)")
    ax.set_title("Self-candidate rank collapse, default config (nr=50, e=300, d=32)\n"
                 "apol / grid / flip-triangulation, all 6 models", fontsize=10, pad=52)

    class_handles = [Patch(facecolor=CLASS_COLOR[c], label=c)
                     for c in ("collapse", "bounded", "escape", "immune")]
    fam_handles = [Patch(facecolor="#8b8a85", hatch=FAMILY_HATCH[f], label=f)
                   for f in FAMILIES]
    leg1 = ax.legend(handles=class_handles, title="holonomy class",
                     loc="upper right", fontsize=8, title_fontsize=8.5)
    ax.add_artist(leg1)
    ax.legend(handles=fam_handles, title="family", loc="upper center",
             fontsize=8, title_fontsize=8.5, ncol=3,
             bbox_to_anchor=(0.5, 1.42))

    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "fig_f4d_synthetic_beatenbyself"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.png/.pdf ({len(results)}/{len(FAMILIES) * len(MODELS)} bars)")

    print(f"\n{'family':8s} {'model':9s} {'n':>5s}  {'P(beaten)':>10s}  "
         f"{'P(beaten|self)':>14s}")
    for fam in FAMILIES:
        for m in MODELS:
            r = results.get((fam, m))
            if r is None:
                print(f"{fam:8s} {m:9s}   -- missing --")
                continue
            print(f"{fam:8s} {m:9s} {r['n']:5d}  {r['P(beaten)']:10.4f}  "
                 f"{r['P(beaten by self | beaten)']:14.4f}")


def plot_dotplot(results):
    """Cleveland dot plot: one row per model, one dot per family, no
    holonomy-class color (that classification belongs in the surrounding
    text, not the chart) -- family identity is the only categorical
    encoding, using the palette's first three slots (validated all-pairs
    CVD-safe for exactly 3 series). Rows are ordered by descending mean, so
    the collapse/bounded/immune grouping still falls out of position alone.
    Low-sample cells (fewer than LOW_N_THRESHOLD "beaten" events backing the
    ratio) render as hollow markers -- the ratio's still shown, just flagged
    as noisy rather than hidden.
    """

    def beaten_n(fam, m):
        r = results.get((fam, m))
        if r is None:
            return 0
        return round(r["P(beaten)"] * r["n"])

    def val(fam, m):
        r = results.get((fam, m))
        return r["P(beaten by self | beaten)"] if r else np.nan

    order = sorted(MODELS, key=lambda m: np.nanmean(
        [val(f, m) for f in CYCLIC]))  # ascending -> plotted bottom-to-top

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = np.arange(len(order))
    for yi, m in enumerate(order):
        xs = [val(f, m) for f in CYCLIC]
        xs_ok = [v for v in xs if not np.isnan(v)]
        if len(xs_ok) > 1:
            ax.plot([min(xs_ok), max(xs_ok)], [yi, yi],
                    color="#c9c8c2", linewidth=1.5, zorder=1)
        for fam, v in zip(CYCLIC, xs):
            if np.isnan(v):
                continue
            low_n = beaten_n(fam, m) < LOW_N_THRESHOLD
            ax.scatter(v, yi, s=42, zorder=3,
                       facecolor="white" if low_n else FAMILY_COLOR[fam],
                       edgecolor=FAMILY_COLOR[fam], linewidth=1.6)

    ax.set_yticks(y, order)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("P(beaten by self | beaten)")
    ax.set_title("Self-candidate rank collapse, default config (nr=50, e=300, d=32)\n"
                 "apol / grid / flip-triangulation, all 6 models", fontsize=10)
    ax.grid(axis="y", visible=False)

    fam_handles = [Patch(facecolor=FAMILY_COLOR[f], label=f) for f in CYCLIC]
    low_n_handle = [plt.scatter([], [], s=42, facecolor="white",
                                edgecolor="#8b8a85", linewidth=1.6,
                                label=f"< {LOW_N_THRESHOLD} beaten events (noisy)")]
    leg1 = ax.legend(handles=fam_handles, title="family", loc="lower right",
                     fontsize=8, title_fontsize=8.5)
    ax.add_artist(leg1)
    ax.legend(handles=low_n_handle, loc="upper left", fontsize=7.5,
             bbox_to_anchor=(0.0, -0.12))

    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "fig_f4d_synthetic_beatenbyself_dotplot"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.png/.pdf")


def _wn18rr_self_top():
    """model -> {scoring_label: value}, from the failure-analysis JSONs'
    precomputed self_top block, averaged over seeds.

    Prefers the per-seed `failure_analysis_v2_<tag>_seed<k>.json` files. The
    single-file `failure_analysis_wn18rr_<tag>.json` is one seed only, and
    reading it here put a self-candidate rate in this figure that disagreed
    with the seed-averaged one in the text.
    """
    out = {m: {} for m in MODELS}
    for label, (tag, _) in WN18RR_JSON.items():
        files = sorted((ROOT / "KGs" / "WN18RR").glob(
            f"failure_analysis_v2_{tag}_seed*.json"))
        if not files:
            f = ROOT / "KGs" / "WN18RR" / f"failure_analysis_wn18rr_{tag}.json"
            files = [f] if f.exists() else []
        if not files:
            continue
        blocks = [json.loads(f.read_text()).get("self_top", {}) for f in files]
        for m in MODELS:
            vals = [b[m]["all"] for b in blocks if m in b]
            if vals:
                out[m][label] = sum(vals) / len(vals)
    return out


def plot_lines_combined(results):
    """Model (x) vs. P(top wrong candidate == self) (y), exactly one line
    per dataset -- the 3 synthetic families plus WN18RR -- so the
    mechanism's model-ordering (TransE/TransH high, RotatE mid,
    MuRE/DistMult/ComplEx near zero) is shown transferring from synthetic to
    a real KG on the same axes, same encoding for every series. Uses the
    unconditioned self-top-candidate rate (not the beaten-conditioned ratio
    from fig_f4d) since that's the field already computed for WN18RR
    (table_wn18rr.tex) and it's defined for every (dataset, model) cell, no
    small-sample gaps to route around. WN18RR reports NegSample scoring
    only, matching the synthetic runs' scoring convention (the base
    config); KvsAll is a second real-KG-only axis of variation and is left
    out here rather than giving WN18RR two lines against the others' one.
    """
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(8, 4.6))

    for fam in FAMILIES:
        ys = [results.get((fam, m), {}).get("P(top wrong cand = self)", np.nan)
              for m in MODELS]
        ax.plot(x, ys, marker="o", markersize=5, linewidth=2,
                color=DATASET_COLOR[fam], label=fam)

    wn = _wn18rr_self_top()
    ys = [wn[m].get("NegSample", np.nan) for m in MODELS]
    ax.plot(x, ys, marker="o", markersize=5, linewidth=2,
            color=DATASET_COLOR["WN18RR"], label="WN18RR")

    ax.set_xticks(x, MODELS)
    ax.set_ylim(-0.02, 1.04)
    ax.set_ylabel("P(top wrong candidate == self)")
    ax.set_title("Self-candidate mechanism: synthetic families + WN18RR\n"
                 "base config (nr=50, e=300, d=32); WN18RR seed0",
                 fontsize=10)
    ax.legend(loc="upper right", fontsize=8, ncol=1)

    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "fig_f4d_selfcand_lines_combined"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.png/.pdf")


# no categorical encoding needed once each dataset gets its own panel --
# faceting already carries the identity that color carried in the combined
# plot, so bars stay a single flat ink tone throughout (text-secondary,
# not a series color -- nothing here is "identity").
NEUTRAL = "#52514e"


def plot_bars_grid(results):
    """2x2 small-multiples, sized thin/narrow for a single column of a
    double-column paper layout (~3.5in total width): one bar panel per
    dataset (apol, grid, triflip, WN18RR), model on x, P(top wrong
    candidate == self) on y. No color at all -- faceting by dataset
    already does the job color did in fig_f4d_selfcand_lines_combined, so
    adding it back here would just be redundant encoding of the same
    variable (dataset identity) twice.
    """
    wn = _wn18rr_self_top()
    panels = list(FAMILIES) + ["WN18RR"]

    def values(panel):
        if panel == "WN18RR":
            return [wn[m].get("NegSample", np.nan) for m in MODELS]
        return [results.get((panel, m), {}).get("P(top wrong cand = self)", np.nan)
                for m in MODELS]

    fig, axes = plt.subplots(2, 2, figsize=(3.6, 4.6), sharex=True, sharey=True)
    x = np.arange(len(MODELS))
    yticks = [0, 0.25, 0.5, 0.75, 1.0]
    ytick_labels = ["0", ".25", ".5", ".75", "1"]
    for ax, panel in zip(axes.flat, panels):
        ax.bar(x, values(panel), width=0.65, color=NEUTRAL)
        ax.set_title(panel, fontsize=8, pad=2)
        ax.set_ylim(0, 1.04)
        ax.set_yticks(yticks, ytick_labels)
        ax.tick_params(axis="y", labelsize=6)

    for ax in axes[:, 0]:
        ax.set_ylabel("self-top frac.", fontsize=8)
    for ax in axes[1, :]:
        ax.set_xticks(x, MODELS, rotation=90, fontsize=6)

    fig.tight_layout(h_pad=0.8, w_pad=0.6)

    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "fig_f4d_selfcand_bars_grid"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.png/.pdf")


def plot_bars_by_model(results, figsize=(5.2, 3.0), tight_bbox=False):
    """Grouped bars, one group per model, 3 planar families per group --
    same shape as the original fig_f4d. Color encodes dataset/family
    (FAMILY_COLOR, the same 3-slot palette as the dot plot); no per-model
    color and no hatch -- one categorical encoding (color = family), not
    two. Same aspect ratio / axis conventions as plot_bars_wn18rr's
    fig_f4b render (5.2in x 3.0in, no tight bbox) so the two sit side by
    side as a matched pair -- synthetic-families vs. WN18RR, same chart
    language, only the bar-grouping differs (one dataset here needs three
    bars per model where WN18RR's standalone chart needs one).
    """
    fig, ax = plt.subplots(figsize=figsize)
    n_fam = len(FAMILIES)
    width = 0.8 / n_fam
    x = np.arange(len(MODELS))
    for fi, fam in enumerate(FAMILIES):
        xs = x + (fi - (n_fam - 1) / 2) * width
        vals = [results.get((fam, m), {}).get("P(top wrong cand = self)", np.nan)
                for m in MODELS]
        ax.bar(xs, vals, width=width * 0.92, color=FAMILY_COLOR[fam])
    ax.set_xticks(x, MODELS, rotation=45, ha="right", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".5", ".75", "1"])
    ax.tick_params(axis="y", labelsize=9)
    ax.set_ylabel("Self-top fraction", fontsize=10.5, fontweight="bold")

    fam_handles = [Patch(facecolor=FAMILY_COLOR[f], label=FAMILY_FULLNAME[f])
                  for f in FAMILIES]
    ax.legend(handles=fam_handles, loc="upper right", fontsize=9.5)

    fig.tight_layout()

    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "fig_f4d_selfcand_bars_by_model"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight" if tight_bbox else None)
    plt.close(fig)
    print(f"wrote {out}.png/.pdf")


def plot_bars_combined(results, figsize=(6.4, 3.0), tight_bbox=True,
                       out_name="fig_f4_selfcand_bars_combined"):
    """The paper figure: one panel, one group per model, four bars per group
    -- the three synthetic families plus WN18RR.

    Supersedes the fig_f4b (WN18RR alone) / fig_f4d (synthetic alone) pair.
    The claim those two panels made jointly is that the *same* four-way
    ordering appears on graphs built under structural control and on a
    benchmark built without reference to the classification; split across two
    axes the reader has to carry six bar heights across a figure boundary to
    check it, and the two panels' y-axes invite the (wrong) reading that the
    absolute rates should match. On one axis the coincidence of orderings is
    the thing you see first.

    Colour encodes dataset identity, using the 4-slot DATASET_COLOR order
    reserved for exactly this synthetic+real combination; WN18RR takes the
    fourth hue rather than its standalone deep blue, since here it shares an
    axis with apol.
    """
    order = list(FAMILIES) + ["WN18RR"]
    wn = _wn18rr_self_top()

    fig, ax = plt.subplots(figsize=figsize)
    n = len(order)
    width = 0.82 / n
    x = np.arange(len(MODELS))
    for di, ds in enumerate(order):
        xs = x + (di - (n - 1) / 2) * width
        errs = None
        if ds == "WN18RR":
            vals = [wn[m].get("NegSample", np.nan) for m in MODELS]
        else:
            vals = [results.get((ds, m), {}).get("P(top wrong cand = self)", np.nan)
                    for m in MODELS]
            errs = [results.get((ds, m), {}).get("sd:P(top wrong cand = self)", 0.0)
                    for m in MODELS]
        ax.bar(xs, vals, width=width * 0.92, color=DATASET_COLOR[ds],
               yerr=errs, error_kw=dict(elinewidth=0.8, capsize=1.4, ecolor="#3d3d3d"))

    ax.set_xticks(x, MODELS, rotation=45, ha="right", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".5", ".75", "1"])
    ax.tick_params(axis="y", labelsize=9)
    ax.set_ylabel("Self-top fraction", fontsize=10.5, fontweight="bold")

    labels = {**FAMILY_FULLNAME, "WN18RR": "WN18RR (real)"}
    ax.legend(handles=[Patch(facecolor=DATASET_COLOR[d], label=labels[d])
                       for d in order],
              loc="upper right", fontsize=9, ncol=2)

    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / out_name
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight" if tight_bbox else None)
    plt.close(fig)
    print(f"wrote {out}.png/.pdf")


def plot_bars_wn18rr(figsize=(3.4, 3.4), title="WN18RR", out_name="fig_f4d_selfcand_bars_wn18rr",
                    tight_bbox=True):
    """Same bar-chart style as plot_bars_by_model, but for WN18RR alone --
    one dataset, so one bar per model (no grouping needed), drawn thicker
    since there's no neighboring-family bar to leave room for. Uses its own
    deeper blue (WN18RR_STANDALONE_COLOR) rather than the yellow reserved
    for WN18RR when it shares an axis with the 3 synthetic families in the
    combined plots. Same axis conventions (Self-top fraction, quarter-tick
    y-axis) so it still reads as a companion to that plot.
    """
    wn = _wn18rr_self_top()
    vals = [wn[m].get("NegSample", np.nan) for m in MODELS]

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(MODELS))
    ax.bar(x, vals, width=0.62, color=WN18RR_STANDALONE_COLOR)
    ax.set_xticks(x, MODELS, rotation=45, ha="right", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".5", ".75", "1"])
    ax.tick_params(axis="y", labelsize=9)
    ax.set_ylabel("Self-top fraction", fontsize=10.5, fontweight="bold")
    if title:
        ax.set_title(title, fontsize=11)

    fig.tight_layout()

    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / out_name
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight" if tight_bbox else None)
    plt.close(fig)
    print(f"wrote {out}.png/.pdf")


if __name__ == "__main__":
    results = collect()
    main(results)
    plot_dotplot(results)
    plot_lines_combined(results)
    plot_bars_grid(results)
    plot_bars_by_model(results)
    plot_bars_wn18rr()
    # re-render at fig_f4b_selfcand_holonomy.pdf's historical aspect ratio
    # (374.4 x 216pt = 5.2in x 3.0in), no title. bbox_inches left at the
    # figure's own canvas size (not "tight") so the aspect ratio is
    # preserved exactly.
    plot_bars_wn18rr(figsize=(5.2, 3.0), title=None,
                     out_name="fig_f4b_selfcand_holonomy", tight_bbox=False)
