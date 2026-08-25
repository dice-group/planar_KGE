"""End-to-end generator: family -> topology stats -> labeling -> split -> files.

Output layout per dataset (under KGs/synthetic_planar/<cell>/):
  full_graph.txt      every emitted triple (h\\tr\\tt) — the realization test
                      trains and evaluates on this file (Train MRR).
  train.txt/test.txt  connectivity-preserving, relation-stratified holdout of
                      full_graph.txt (splits.pattern_aware_split: ~test_frac
                      of every relation — generic and diverse — with the
                      guarantee that a symmetric/inverse pattern instance
                      never loses both directions, so the pattern-role test
                      slice is 100% entailed) — the generalization test
                      trains on train.txt and evaluates on test.txt; read
                      the headline Test MRR alongside eval_report.json's
                      per-role breakdown post hoc.
  detour_lengths.json  each test triple -> its shortest-path detour length in
                      train's entity graph (splits.test_detour_lengths) --
                      post-hoc difficulty axis, not read by dicee. Named
                      without "train"/"test"/"valid" substrings
                      deliberately: dicee's dataset_dir loader globs and
                      classifies every file in the directory by a plain
                      substring match on those three tokens, so a sidecar
                      file containing one would be misread as a split file
                      (see exp_runner/trainer.py's generalization
                      path-substring guard for the directory-name version
                      of the same gotcha).
  pattern_registry.json  every injected (cardinality/symmetric/inverse)
                      pattern instance with role tags.
  manifest.json       requested + realized + split stats (including the
                      test set's by_role breakdown, entailed count and
                      detour summary), the single source of truth for the
                      cell.
"""

import json
import os
from pathlib import Path

import networkx as nx

from . import topology
from .labeling import Knobs, Labeler, Signature, background_count_for_cf
from .splits import (pattern_aware_split, premise_ablated_split, summarize_detour,
                     test_detour_lengths, verify_connected_split)


def normalize(G):
    """Canonical integer node ids 0..n-1 (sorted original order)."""
    return nx.convert_node_labels_to_integers(G, ordering="sorted")


def _build_labeled(family, knobs: Knobs, signature: Signature | None,
                   topo_seed: int, label_seed: int,
                   cf_target: float | None = None):
    G = normalize(family.generate(topo_seed))
    topo = topology.analyze(G)

    if signature is None:
        signature = Signature()
    if cf_target is not None:
        n_pat = signature.size - signature.n_background
        pattern_mass = knobs.rho_card + knobs.rho_sym + knobs.rho_inv
        expected_bg_edges = int(topo["m"] * max(1.0 - pattern_mass, 0.0))
        signature.n_background = background_count_for_cf(
            topo["beta"], cf_target, n_pat,
            usable_slots=expected_bg_edges + n_pat)

    labeled = Labeler(signature, knobs).label(G, topo, label_seed)
    return G, labeled, topo, signature


def generate_dataset(family, knobs: Knobs, signature: Signature | None,
                     topo_seed: int, label_seed: int, outdir: str,
                     cf_target: float | None = None,
                     test_frac: float = 0.1) -> dict:
    """Realize one cell to disk. Returns the manifest dict (also written to
    manifest.json)."""
    G, labeled, topo, signature = _build_labeled(
        family, knobs, signature, topo_seed, label_seed, cf_target)

    rows = [(t.h, t.r, t.t) for t in labeled.triples]
    parts = pattern_aware_split(rows, test_frac=test_frac,
                                seed=label_seed + 1)
    problems = verify_connected_split(parts["train"], parts["test"], rows)
    detour = test_detour_lengths(parts["train"], parts["test"])

    out = Path(outdir)
    os.makedirs(out, exist_ok=True)
    with open(out / "full_graph.txt", "w") as f:
        for t in labeled.triples:
            f.write(t.line() + "\n")
    for fname, key in (("train.txt", "train"), ("test.txt", "test")):
        with open(out / fname, "w") as f:
            for h, r, t in parts[key]:
                f.write(f"{h}\t{r}\t{t}\n")
    with open(out / "pattern_registry.json", "w") as f:
        json.dump(labeled.registry, f, indent=1)
    with open(out / "detour_lengths.json", "w") as f:
        json.dump({f"{h}\t{r}\t{t}": d for (h, r, t), d in detour.items()}, f, indent=1)

    manifest = {
        "identity": {"family": family.name, "topo_seed": topo_seed,
                     "label_seed": label_seed, "generator": "cyclopse-1.0"},
        "requested": {"family_params": family.params,
                      "knobs": vars(knobs),
                      "signature": vars(signature),
                      **({"cf_target": cf_target} if cf_target else {})},
        "topology": {k: v for k, v in topo.items() if k != "hubs"} | {"n_hubs": len(topo["hubs"])},
        "realized": labeled.realized,
        "violations": labeled.violations,
        "splits": parts["stats"] | {"invariant_problems": problems,
                                    "test_detour": summarize_detour(detour)},
    }
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def generate_ablated_dataset(family, knobs: Knobs, signature: Signature | None,
                             topo_seed: int, label_seed: int, outdir: str,
                             cf_target: float | None = None,
                             test_frac: float = 0.1,
                             ablate_roles: tuple = ("inverse",)) -> dict:
    """Paired premise-ablation control for generate_dataset (item D of the
    mediation-chain plan). Same topo_seed/label_seed/cf_target, so
    topology, labeling and the split's test.txt are IDENTICAL to the plain
    generate_dataset cell -- the only difference: for every held-out
    `ablate_roles` test triple, its entailing partner (the reverse
    direction, still in train under the plain split) is ALSO removed from
    train. Delta = MRR(paired plain cell's inverse slice) -
    MRR(this cell's inverse slice) is the rule-use signal with
    interpolation subtracted out.

    Same file layout as generate_dataset, plus
    manifest.splits.n_ablated_premises."""
    G, labeled, topo, signature = _build_labeled(
        family, knobs, signature, topo_seed, label_seed, cf_target)

    rows = [(t.h, t.r, t.t) for t in labeled.triples]
    parts = premise_ablated_split(rows, test_frac=test_frac, seed=label_seed + 1,
                                  ablate_roles=ablate_roles)
    problems = verify_connected_split(parts["train"], parts["test"], rows)
    detour = test_detour_lengths(parts["train"], parts["test"])

    out = Path(outdir)
    os.makedirs(out, exist_ok=True)
    with open(out / "full_graph.txt", "w") as f:
        for t in labeled.triples:
            f.write(t.line() + "\n")
    for fname, key in (("train.txt", "train"), ("test.txt", "test")):
        with open(out / fname, "w") as f:
            for h, r, t in parts[key]:
                f.write(f"{h}\t{r}\t{t}\n")
    with open(out / "pattern_registry.json", "w") as f:
        json.dump(labeled.registry, f, indent=1)
    with open(out / "detour_lengths.json", "w") as f:
        json.dump({f"{h}\t{r}\t{t}": d for (h, r, t), d in detour.items()}, f, indent=1)

    manifest = {
        "identity": {"family": family.name, "topo_seed": topo_seed,
                     "label_seed": label_seed, "generator": "cyclopse-1.0",
                     "split_protocol": "premise_ablated", "ablate_roles": list(ablate_roles)},
        "requested": {"family_params": family.params,
                      "knobs": vars(knobs),
                      "signature": vars(signature),
                      **({"cf_target": cf_target} if cf_target else {})},
        "topology": {k: v for k, v in topo.items() if k != "hubs"} | {"n_hubs": len(topo["hubs"])},
        "realized": labeled.realized,
        "violations": labeled.violations,
        "splits": parts["stats"] | {"invariant_problems": problems,
                                    "test_detour": summarize_detour(detour)},
    }
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest
