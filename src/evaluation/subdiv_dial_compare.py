#!/usr/bin/env python3
"""subdiv_dial_compare.py -- read the two subdivision dials against each other.

Both dials lengthen every cycle of the same base cell by a factor (k+1). They
differ only in how the new edges are labelled:

    diverse dial (girth_dial):    new edges draw fresh labels -> |C| up, q(C) up
    reuse   dial (subdiv_reuse):  new edges carry the source edge's own label,
                                  so |C| up, q(C) flat, and beta and |R| fixed

The Cauchy-Schwarz reading of L_2 = sum_C m_C/q(C)^2 predicts damage stays FLAT
along the reuse dial (per-edge demanded residual D^2/L^2 is invariant under
path-constant labelling) while the diverse dial recovers. Flat-here plus
recover-there isolates label dilution, not length, as the operative variable.

Seed 0 of the diverse dial lives in Experiments/girth_dial/ (label seed 0,
random_seed 0); training seeds 1-4 live in Experiments/girth_dial_ts/. The
reuse dial is all under Experiments/subdiv_reuse/. Missing runs are reported,
never silently dropped.

    .venv/bin/python src/evaluation/subdiv_dial_compare.py
    .venv/bin/python src/evaluation/subdiv_dial_compare.py --role background
"""
import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("TransE", "TransH", "MuRE", "RotatE", "DistMult", "ComplEx")
BASES = ("apol", "outer")
SEEDS = (0, 1, 2, 3, 4)


def read(run: Path, role: str | None):
    f = run / "eval_report.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if role:
        d = d.get("by_role", {}).get(role)
        if not d:
            return None
    return d.get("H@1")


def diverse_path(base, k, model, seed):
    if seed == 0:
        return ROOT / "Experiments" / "girth_dial" / \
            f"girth_{base}_k{k}_{model}_nr050_e300_real"
    return ROOT / "Experiments" / "girth_dial_ts" / \
        f"girthts_{base}_k{k}_{model}_s{seed}"


def reuse_path(base, k, model, seed):
    if k == 0:                      # k=0 cell is shared with the diverse dial
        return diverse_path(base, 0, model, seed)
    return ROOT / "Experiments" / "subdiv_reuse" / \
        f"subdivreuse_{base}_rk{k}_{model}_s{seed}"


def collect(role):
    out, missing = {}, []
    for dial, pather in (("diverse", diverse_path), ("reuse", reuse_path)):
        for base in BASES:
            for k in (0, 1, 2, 3):
                for model in MODELS:
                    vals = []
                    for s in SEEDS:
                        p = pather(base, k, model, s)
                        v = read(p, role)
                        if v is None:
                            missing.append(p.name)
                        else:
                            vals.append(v)
                    out[(dial, base, k, model)] = vals
    return out, missing


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", default=None,
                    help="restrict to a role slice (background|cardinality|inverse); "
                         "default: all triples")
    a = ap.parse_args()

    data, missing = collect(a.role)
    label = a.role or "all triples"
    print(f"Realization Hits@1 ({label}), mean +/- sd over training seeds\n")

    for base in BASES:
        print(f"=== {base} " + "=" * 56)
        hdr = f"{'model':9s} {'dial':8s}" + "".join(f"{'k='+str(k):>16s}" for k in (0, 1, 2, 3)) + "    delta(k3-k0)"
        print(hdr)
        print("-" * len(hdr))
        for model in MODELS:
            for dial in ("diverse", "reuse"):
                cells = [data[(dial, base, k, model)] for k in (0, 1, 2, 3)]
                row = f"{model:9s} {dial:8s}"
                for v in cells:
                    if not v:
                        row += f"{'--':>16s}"
                    elif len(v) == 1:
                        row += f"{v[0]:>11.3f}{'(1)':>5s}"
                    else:
                        row += f"{st.mean(v):>10.3f}+-{st.stdev(v):.3f}"
                if cells[0] and cells[3]:
                    row += f"{st.mean(cells[3]) - st.mean(cells[0]):>+15.3f}"
                print(row)
            print()

    if missing:
        from collections import Counter
        c = Counter(n.split("_")[0] for n in missing)
        print(f"MISSING {len(missing)} runs: " + ", ".join(f"{k} {v}" for k, v in c.items()))
        print("  e.g. " + ", ".join(missing[:4]))
    else:
        print("All runs present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
