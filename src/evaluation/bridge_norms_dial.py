#!/usr/bin/env python3
"""bridge_norms_dial.py -- the premise's left side on the two subdivision dials.

`bridge_norms.py` decomposes P_self into median ||r|| against median ||eps||
along the fixed-skeleton VOCABULARY sweep, where beta/|R| moves through its
denominator. That sweep is a correlation: many things move with |R|.

The subdivision dials are the intervention. At each level k the two dials are
matched on |V|, |E|, beta, |R| (within one label), mean cycle length |C| and
sum 1/|C|^2; the ONLY quantity that differs is q(C), the distinct relations per
cycle -- 9.82 against 2.90 at apol k=3. So reading ||r||/||eps|| across the two
dials at fixed k asks whether the premise's left side tracks q(C) with
everything else held fixed. That is the polychromatic case eq. (3) cannot
reach: it bounds ||r|| only on walks repeating a single label.

Prediction. If the mechanism is label dilution pressing relation norms down,
||r||/||eps|| should be HIGH on the diverse dial (labels spread, each relation
lightly constrained) and LOW on the reuse dial (labels concentrated), and the
gap should widen with k.

    .venv/bin/python src/evaluation/bridge_norms_dial.py
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper_exp" / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from evaluation.bridge_norms import measure  # noqa: E402

KGS = ROOT / "KGs" / "synthetic_planar"
MODELS = ("TransE", "TransH")
BASES = ("apol", "outer")
SEEDS = (0, 1, 2, 3, 4)


def graph_path(dial, base, k):
    if k == 0:
        return KGS / "girth_dial" / f"{base}_k0" / "full_graph.txt"
    if dial == "diverse":
        return KGS / "girth_dial" / f"{base}_k{k}" / "full_graph.txt"
    return KGS / "subdiv_reuse" / f"{base}_rk{k}" / "full_graph.txt"


def run_path(dial, base, k, model, seed):
    if k == 0 or dial == "diverse":
        if seed == 0:
            return ROOT / "Experiments" / "girth_dial" / \
                f"girth_{base}_k{k}_{model}_nr050_e300_real"
        return ROOT / "Experiments" / "girth_dial_ts" / \
            f"girthts_{base}_k{k}_{model}_s{seed}"
    return ROOT / "Experiments" / "subdiv_reuse" / \
        f"subdivreuse_{base}_rk{k}_{model}_s{seed}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    models = a.models.split(",")

    print("Premise decomposition on the two dials. Both dials share the k=0 cell.")
    print("Medians in entity-scale units; mean over available training seeds.\n")

    for base in BASES:
        for model in models:
            print(f"=== {base} / {model} " + "=" * 42)
            print(f"{'k':>2s} {'dial':9s} {'q(C)':>6s} {'||r||':>8s} {'||eps||':>8s} "
                  f"{'r/eps':>7s} {'P_self':>7s} {'H@1':>7s} {'n':>3s}")
            rows = {}
            for k in (0, 1, 2, 3):
                dials = ["shared"] if k == 0 else ["diverse", "reuse"]
                for dial in dials:
                    d = "diverse" if dial in ("shared", "diverse") else "reuse"
                    ms = [m for m in (measure(run_path(d, base, k, model, s),
                                              graph_path(d, base, k), model)
                                      for s in SEEDS) if m]
                    if not ms:
                        print(f"{k:2d} {dial:9s} {'--  no runs':>40s}")
                        continue
                    agg = {key: st.mean([m[key] for m in ms]) for key in ms[0]}
                    rows[(k, dial)] = agg
                    ratio = agg["median_rnorm"] / agg["median_eps"]
                    print(f"{k:2d} {dial:9s} {'':>6s} {agg['median_rnorm']:8.3f} "
                          f"{agg['median_eps']:8.3f} {ratio:7.2f} "
                          f"{agg['p_self']:7.3f} {agg['h1']:7.3f} {len(ms):3d}")
            # the contrast: diverse minus reuse at each k
            print("   contrast (diverse - reuse):")
            for k in (1, 2, 3):
                if (k, "diverse") in rows and (k, "reuse") in rows:
                    dv, rs = rows[(k, "diverse")], rows[(k, "reuse")]
                    rd = dv["median_rnorm"] / dv["median_eps"]
                    rr = rs["median_rnorm"] / rs["median_eps"]
                    print(f"     k={k}:  d(r/eps) {rd - rr:+7.2f}   "
                          f"d(P_self) {dv['p_self'] - rs['p_self']:+7.3f}   "
                          f"d(H@1) {dv['h1'] - rs['h1']:+7.3f}")
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
