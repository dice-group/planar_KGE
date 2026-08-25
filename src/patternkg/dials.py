"""Non-default synthetic-graph generators: paper-specific sweeps ("dials")
needed by scripts/02-06 and scripts/11, on top of the default 7-family
suite (suite.py / main.py generate). Each class is reachable through
`main.py dial <name> --params '{...}'`; a `method`/`mode` param picks
between two closely related generators where one pair used to be two
scripts (one reading the other's output, or the same sweep on a cyclic vs.
acyclic skeleton).
"""

import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import networkx as nx

from . import splits
from .diagnostics.cycle_diagnostic import cycle_constraint_rank
from .families import FAMILIES, RingChords
from .labeling import Knobs, Signature
from .pipeline import _build_labeled, generate_dataset

ROOT = Path(__file__).resolve().parents[2]
KGS = ROOT / "KGs" / "synthetic_planar"


class Dial:
    name = "abstract"

    def run(self, **kwargs) -> list[dict]:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------- #
# |R| realized by the Apollonian cyclic sweep at each of its 13 grid
# points. |E| = 2994, beta = 1995 there.
_APOL_R = (8, 10, 13, 19, 30, 50, 85, 145, 255, 455, 805, 1505, 2398)
_APOL_E = 2994
_ACYC_B = tuple(sorted({max(2, round(r * 999 / _APOL_E)) for r in _APOL_R}))


class VocabularySweepDial(Dial):
    """Sweeps the relation-vocabulary size on a fixed skeleton (Signature
    varies, topology/seed/edges fixed), reading Train Hits@1 against
    beta/|R| (sec:res-dose). `method="acyclic"` is the beta=0 control on a
    tree, matched to the Apollonian sweep's realized |R| grid
    (sec:res-frequency): |E|/|R| moves the same way with beta pinned at 0,
    isolating cyclic load from ordinary relation frequency."""
    name = "vocab_sweep"

    DEFAULT_N_VALUES = (3, 5, 8, 14, 25, 45, 80, 140, 250, 450, 800)

    APOL_R = _APOL_R
    APOL_E = _APOL_E
    # arm: (n_vertices, |R| grid, patterns_on)
    ARMS = {
        "A": (2995, _APOL_R, False),
        "B": (1000, _ACYC_B, False),
        "C": (1000, tuple(r for r in _ACYC_B if r >= 12), True),
    }
    TAGS = {"A": "acyc_E", "B": "acyc_V", "C": "acyc_inv"}

    def run(self, method: str = "cyclic", **kwargs) -> list[dict]:
        if method == "cyclic":
            return self._run_cyclic(**kwargs)
        if method == "acyclic":
            return self._run_acyclic(**kwargs)
        raise ValueError(f"unknown method {method!r}")

    @staticmethod
    def _knobs() -> Knobs:
        return Knobs(rho_sym=0.0, rho_inv=0.05, rho_card=0.15, phi=1.0)

    def _run_cyclic(self, family: str = "outerplanar",
                    family_kwargs: dict | None = None, tag: str = "outer",
                    topo_seed: int = 0, label_seeds=(0,),
                    n_values=None) -> list[dict]:
        family_kwargs = family_kwargs or {"n": 1000, "chord_frac": 1.0}
        n_values = n_values or self.DEFAULT_N_VALUES
        root = KGS / f"load_sweep_{tag}"
        fam = FAMILIES[family](**family_kwargs)
        rows = []
        for label_seed in label_seeds:
            for n_bg in n_values:
                suffix = "" if label_seed == 0 else f"_s{label_seed}"
                name = f"nbg{n_bg:04d}{suffix}"
                sig = Signature(n_background=n_bg, n_sym=0, n_inv=2,
                                n_card_1n=1, n_card_n1=1, n_card_nn=1)
                manifest = generate_dataset(
                    fam, self._knobs(), sig, topo_seed=topo_seed,
                    label_seed=label_seed, outdir=str(root / name),
                    cf_target=None, test_frac=0.1)
                beta = manifest["topology"]["beta"]
                r_declared = manifest["realized"]["R_declared"]
                r_used = manifest["realized"]["R_used"]
                rows.append((name, n_bg, label_seed, beta, r_declared, r_used))
                print(f"{name}: n_background={n_bg} beta={beta} R_declared={r_declared} "
                      f"R_used={r_used} beta/R_declared={beta / r_declared:.3f} "
                      f"n_test_entailed={manifest['splits']['n_test_entailed']}")
        return rows

    def _spec_acyclic(self, arm: str, r_target: int):
        if self.ARMS[arm][2]:                 # arm C: load-sweep defaults
            return (Knobs(rho_sym=0.0, rho_inv=0.05, rho_card=0.15, phi=1.0),
                    Signature(n_background=r_target - 7, n_sym=0, n_inv=2,
                              n_card_1n=1, n_card_n1=1, n_card_nn=1))
        return (Knobs(rho_sym=0.0, rho_inv=0.0, rho_card=0.0, phi=1.0),
                Signature(n_background=r_target, n_sym=0, n_inv=0,
                          n_card_1n=0, n_card_n1=0, n_card_nn=0))

    def _run_acyclic(self, arms=None, dry_run: bool = False) -> list[dict]:
        rows = []
        for arm in (arms or sorted(self.ARMS)):
            n, grid, _ = self.ARMS[arm]
            tag = self.TAGS[arm]
            root = KGS / f"load_sweep_{tag}"
            family = FAMILIES["tree"](n=n)
            arm_rows = []
            for r_target in grid:
                knobs, sig = self._spec_acyclic(arm, r_target)
                name = f"r{r_target:04d}"
                if dry_run:
                    print(f"[{tag}] {name}: n={n} n_background={sig.n_background} "
                          f"|R|_declared={sig.size} E/R~{(n - 1) / sig.size:.1f}")
                    continue
                manifest = generate_dataset(
                    family, knobs, sig, topo_seed=0, label_seed=0,
                    outdir=str(root / name), cf_target=None, test_frac=0.1)
                topo, real = manifest["topology"], manifest["realized"]
                e = topo.get("m") or topo.get("E")
                row = dict(cell=name, n=n, beta=topo["beta"], E=e,
                          R_declared=real["R_declared"], R_used=real["R_used"],
                          E_over_R=e / real["R_used"])
                arm_rows.append(row)
                print(f"[{tag}] {name}: beta={topo['beta']} E={e} "
                      f"R_used={real['R_used']} E/R={e / real['R_used']:.1f}")
            if arm_rows:
                assert all(r["beta"] == 0 for r in arm_rows), "arm is not acyclic"
                (root / "sweep_index.json").write_text(json.dumps(arm_rows, indent=2))
            rows += arm_rows
        return rows


# --------------------------------------------------------------------- #
class SubdivisionDial(Dial):
    """Girth dial at fixed beta (sec:res-dial): every edge of a base
    skeleton is replaced by a path of sub_k+1 edges. `mode="diverse"`
    (default) freshly labels the new edges (a cycle's distinct-relation
    count q(C) grows with length); `mode="reuse"` instead post-processes an
    already-generated `mode="diverse"` sub_k=0 cell, giving every edge on a
    replacement path the SAME label as the edge it replaced -- length grows
    but q(C) does not, isolating length from label dilution."""
    name = "subdivision"

    # base tag -> (Subdivided base-family kwargs, n_background)
    BASES = {
        "apol":  (dict(base="apollonian", n=1000), 25),
        "outer": (dict(base="outerplanar", n=1000, chord_frac=1.0), 5),
        "tree":  (dict(base="tree", n=1000), 20),
    }
    DEFAULT_SUB_K = (0, 1, 2, 3)

    def run(self, mode: str = "diverse", **kwargs) -> list[dict]:
        if mode == "diverse":
            return self._run_diverse(**kwargs)
        if mode == "reuse":
            return self._run_reuse(**kwargs)
        raise ValueError(f"unknown mode {mode!r}")

    @staticmethod
    def _knobs() -> Knobs:
        return Knobs(rho_sym=0.0, rho_inv=0.05, rho_card=0.15, phi=1.0)

    def _run_diverse(self, bases=None, sub_ks=None, topo_seed: int = 0,
                     label_seeds=(0,)) -> list[dict]:
        bases = bases or tuple(self.BASES)
        sub_ks = sub_ks or self.DEFAULT_SUB_K
        root = KGS / "girth_dial"
        rows = []
        for base in bases:
            base_kwargs, n_bg = self.BASES[base]
            for label_seed in label_seeds:
                for k in sub_ks:
                    suffix = "" if label_seed == 0 else f"_s{label_seed}"
                    name = f"{base}_k{k}{suffix}"
                    sig = Signature(n_background=n_bg, n_sym=0, n_inv=2,
                                    n_card_1n=1, n_card_n1=1, n_card_nn=1)
                    manifest = generate_dataset(
                        FAMILIES["subdivided"](sub_k=k, **base_kwargs),
                        self._knobs(), sig, topo_seed=topo_seed,
                        label_seed=label_seed, outdir=str(root / name),
                        cf_target=None, test_frac=0.1)
                    topo = manifest["topology"]
                    rows.append({"name": name, **topo})
                    print(f"{name}: n={topo['n']} m={topo['m']} beta={topo['beta']} "
                          f"R_declared={manifest['realized']['R_declared']} "
                          f"beta/R={topo['beta'] / manifest['realized']['R_declared']:.2f}")
        return rows

    @staticmethod
    def _read_triples(p: Path):
        out = []
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            h, r, t = line.split("\t")
            out.append((h, r, t))
        return out

    @staticmethod
    def _subdivide(triples, k: int, tag: str):
        """Replace each (h, r, t) with a path of k+1 edges, all labelled r.
        Intermediate vertices are minted per skeleton edge (not per triple),
        so parallel triples on the same pair (inverse/cardinality) share one
        path instead of each becoming its own independent cycle."""
        if k == 0:
            return list(triples)
        paths, out = {}, []
        for h, r, t in triples:
            if h == t:
                out.append((h, r, t))
                continue
            key = frozenset((h, t))
            if key not in paths:
                a, b = sorted((h, t))
                eid = len(paths)
                paths[key] = (a, b, [f"sd{tag}_{eid}_{j}" for j in range(k)])
            a, b, mids = paths[key]
            chain = [a, *mids, b] if h == a else [b, *reversed(mids), a]
            for u, v in zip(chain, chain[1:]):
                out.append((u, r, v))
        return out

    @staticmethod
    def _stats(triples):
        V = {x for h, _, t in triples for x in (h, t)}
        R = {r for _, r, _ in triples}
        E = {frozenset((h, t)) for h, _, t in triples if h != t}
        return dict(n_triples=len(triples), n_vertices=len(V), n_relations=len(R),
                    n_edges=len(E), beta=len(E) - len(V) + 1)

    def _build_reuse(self, base_cell: Path, k: int, out_dir: Path,
                     test_frac=0.1, seed=0) -> dict:
        triples = self._read_triples(base_cell / "full_graph.txt")
        for h, _, t in triples:
            if h.startswith("sd") or t.startswith("sd"):
                raise SystemExit(f"{base_cell}: base vertex name collides with "
                                 "the 'sd' prefix this dial mints")
        sub = self._subdivide(triples, k, tag=f"{base_cell.name}k{k}")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "full_graph.txt").write_text(
            "".join(f"{h}\t{r}\t{t}\n" for h, r, t in sub))

        rng = random.Random(seed)
        idx = list(range(len(sub)))
        rng.shuffle(idx)
        n_test = max(1, int(round(test_frac * len(sub))))
        test = set(idx[:n_test])
        (out_dir / "train.txt").write_text(
            "".join(f"{h}\t{r}\t{t}\n" for i, (h, r, t) in enumerate(sub) if i not in test))
        (out_dir / "test.txt").write_text(
            "".join(f"{h}\t{r}\t{t}\n" for i, (h, r, t) in enumerate(sub) if i in test))

        base_s, sub_s = self._stats(triples), self._stats(sub)
        man = dict(source=str(base_cell.relative_to(ROOT)), sub_k=k,
                   labeling="path-constant (reuses the source edge's label)",
                   base=base_s, subdivided=sub_s,
                   invariants_held=dict(
                       beta=base_s["beta"] == sub_s["beta"],
                       n_relations=base_s["n_relations"] == sub_s["n_relations"]))
        (out_dir / "manifest.json").write_text(json.dumps(man, indent=2))
        return man

    def _run_reuse(self, bases=("apol", "outer"), sub_ks=(1, 2, 3),
                   label_seeds=(0,)) -> list[dict]:
        src_root = KGS / "girth_dial"
        out_root = KGS / "subdiv_reuse"
        rows = []
        for base in bases:
            for ls in label_seeds:
                suffix = "" if ls == 0 else f"_s{ls}"
                src = src_root / f"{base}_k0{suffix}"
                if not src.exists():
                    print(f"skip {src.name}: not on disk (run mode='diverse' first)")
                    continue
                for k in sub_ks:
                    name = f"{base}_rk{k}{suffix}"
                    man = self._build_reuse(src, k, out_root / name)
                    rows.append({"name": name, **man})
                    b, s = man["base"], man["subdivided"]
                    ok = all(man["invariants_held"].values())
                    print(f"{name}: triples {b['n_triples']}->{s['n_triples']}  "
                          f"V {b['n_vertices']}->{s['n_vertices']}  "
                          f"beta {b['beta']}->{s['beta']}  |R| {s['n_relations']}  "
                          f"invariants={'OK' if ok else 'VIOLATED'}")
        return rows


# --------------------------------------------------------------------- #
class RAxisDial(Dial):
    """The (beta/R x R) cell grid (sec:res-holdout): does the absolute
    relation count R modulate translational failure beyond beta/R? Each
    cell fixes |V| on a RingChords skeleton so realized beta = beta exactly
    at any R. `method="grid"` (default) is the realization-protocol grid;
    `method="dose_splits"` is its held-out generalization-protocol twin --
    same beta/R axis, plus a train/test split shared across every point of
    a sweep (splits.dose_matched_split), matched in |E| and |R| across the
    apol/ring_chords arms so only beta differs."""
    name = "r_axis"

    DEFAULT_RHOS = (0.5, 1.0, 2.0, 4.0)
    DEFAULT_RS = (8, 16, 32, 64, 128)

    # dose_splits axis: |E| = 2994 in every arm (the Apollonian cell's edge
    # count), |R| grid = the Apollonian arm's realized vocabulary sizes.
    EDGES = 2994
    R_GRID = (12, 19, 30, 50, 85, 145, 255, 455, 805, 1505)
    ARMS = {
        "apol":       ("apollonian", {"n": 1000}),
        "ring_b1995": ("ring_chords", {"n": EDGES - 1995 + 1, "beta": 1995}),
        "ring_b0900": ("ring_chords", {"n": EDGES - 900 + 1, "beta": 900}),
        "ring_b0300": ("ring_chords", {"n": EDGES - 300 + 1, "beta": 300}),
    }
    QUOTAS = {"entailed": 60, "background": 100, "cardinality": 40}
    CLASS_FILES = (("entailed", "test_entailed.txt"),
                   ("background", "test_background.txt"),
                   ("cardinality", "test_cardinality.txt"))

    def run(self, method: str = "grid", **kwargs) -> list[dict]:
        if method == "grid":
            return self._run_grid(**kwargs)
        if method == "dose_splits":
            return self._run_dose_splits(**kwargs)
        raise ValueError(f"unknown method {method!r}")

    @staticmethod
    def _cell_name(rho: float, R: int) -> str:
        return f"rax_rho{f'{rho:g}'.replace('.', 'p')}_R{R:03d}"

    def _measure(self, outdir: Path, manifest: dict, rho: float, R: int,
                beta_target: int) -> dict:
        triples = []
        with open(outdir / "full_graph.txt") as f:
            for line in f:
                p = line.split()
                if len(p) >= 3:
                    triples.append((p[0], p[1], p[2]))
        kappa, _ = cycle_constraint_rank(triples)
        topo, realized = manifest["topology"], manifest["realized"]
        R_used, beta = realized["R_used"], topo["beta"]
        return {
            "cell": outdir.name, "rho_target": rho, "R_target": R,
            "beta_target": beta_target, "n": topo["n"], "m": topo["m"],
            "beta": beta, "R_declared": realized["R_declared"], "R_used": R_used,
            "kappa": kappa, "slack": R_used - kappa,
            "beta_over_R": round(beta / R_used, 4) if R_used else None,
            "kappa_over_R": round(kappa / R_used, 4) if R_used else None,
            "delta_violations": manifest["violations"].get("delta_unavoidable", 0),
        }

    def _run_grid(self, n: int = 1000, rhos=None, Rs=None, topo_seed: int = 0,
                 label_seed: int = 0, force: bool = False) -> list[dict]:
        rhos = [float(r) for r in (rhos or self.DEFAULT_RHOS)]
        Rs = [int(r) for r in (Rs or self.DEFAULT_RS)]
        outbase = KGS / "r_axis"
        outbase.mkdir(parents=True, exist_ok=True)
        index = []
        for rho in rhos:
            for R in Rs:
                beta_target = max(int(round(rho * R)), 1)
                name = self._cell_name(rho, R)
                outdir = outbase / name
                if (outdir / "manifest.json").exists() and not force:
                    manifest = json.load(open(outdir / "manifest.json"))
                else:
                    fam = RingChords(n=n, beta=beta_target)
                    sig = Signature(n_background=R, n_sym=0, n_inv=0,
                                    n_card_1n=0, n_card_n1=0, n_card_nn=0)
                    knobs = Knobs(rho_sym=0.0, rho_inv=0.0, rho_card=0.0,
                                 phi=1.0, delta_safe=True, surjective=True)
                    manifest = generate_dataset(
                        fam, knobs, sig, topo_seed=topo_seed,
                        label_seed=label_seed, outdir=str(outdir),
                        cf_target=None, test_frac=0.1)
                rec = self._measure(outdir, manifest, rho, R, beta_target)
                index.append(rec)
                print(f"[{rec['cell']:20}] beta={rec['beta']:4} R={rec['R_used']:4} "
                      f"kappa={rec['kappa']:4} slack={rec['slack']:4} "
                      f"b/R={rec['beta_over_R']:.2f} k/R={rec['kappa_over_R']:.2f} "
                      f"dviol={rec['delta_violations']}", flush=True)
        index.sort(key=lambda r: (r["rho_target"], r["R_target"]))
        (outbase / "r_axis_index.json").write_text(json.dumps(index, indent=1))
        return index

    def _family(self, name, kwargs):
        if name == "ring_chords":
            return RingChords(**kwargs)
        return FAMILIES[name](**kwargs)

    def _spec_dose(self, r_target: int):
        return (Knobs(rho_sym=0.0, rho_inv=0.05, rho_card=0.15, phi=1.0),
                Signature(n_background=r_target - 7, n_sym=0, n_inv=2,
                          n_card_1n=1, n_card_n1=1, n_card_nn=1))

    def _run_dose_splits(self, arms=None, r_grid=None, quotas=None,
                         dry_run: bool = False, force: bool = False) -> list[dict]:
        arms = arms or tuple(self.ARMS)
        r_grid = r_grid or self.R_GRID
        quotas = dict(quotas or self.QUOTAS)
        outbase = KGS / "dose_splits"
        rows = []
        for arm in arms:
            fam_name, fam_kwargs = self.ARMS[arm]
            family = self._family(fam_name, fam_kwargs)
            point_rows, meta = {}, {}
            for r_target in r_grid:
                knobs, sig = self._spec_dose(r_target)
                _, labeled, topo, _ = _build_labeled(
                    family, knobs, sig, topo_seed=0, label_seed=0, cf_target=None)
                name = f"r{r_target:04d}"
                point_rows[name] = [(t.h, t.r, t.t) for t in labeled.triples]
                meta[name] = {"topology": {k: v for k, v in topo.items() if k != "hubs"},
                              "realized": labeled.realized,
                              "violations": labeled.violations,
                              "r_target": r_target}
                if dry_run:
                    print(f"[{arm}] {name}: n={topo['n']} m={topo['m']} "
                          f"beta={topo['beta']} R_used={labeled.realized['R_used']}",
                          flush=True)
            if dry_run:
                continue

            res = splits.dose_matched_split(point_rows, quotas=quotas, seed=0)
            dose = res["stats"]["dose"]
            print(f"[{arm}] held-out edge set: {dose['realized']} "
                  f"(requested {dose['requested']}; {dose['n_candidate_pairs']} candidate "
                  f"pairs, {dose['n_reserved_pinned_by_connectivity']} reserved pairs "
                  f"pinned by connectivity, {dose['n_blocked_by_rel_floor']} blocked by "
                  f"the per-relation floor)", flush=True)

            for name, parts in res["points"].items():
                # flat, arm-qualified dirs: the dispatcher tags a job by the
                # dataset path's basename, so "apol/r0012" and
                # "ring_b0300/r0012" would collide into one job name.
                outdir = outbase / f"{arm}_{name}"
                outdir.mkdir(parents=True, exist_ok=True)
                if (outdir / "dose_manifest.json").exists() and not force:
                    rows.append(json.load(open(outdir / "dose_manifest.json"))["axis"])
                    continue
                full = point_rows[name]
                _write_triples(outdir / "full_graph.txt", full)
                _write_triples(outdir / "train.txt", parts["train"])
                _write_triples(outdir / "test.txt", parts["test"])
                for cls, fname in self.CLASS_FILES:
                    _write_triples(outdir / fname,
                                   [tr for tr, c in zip(parts["test"], res["test_classes"])
                                    if c == cls])

                problems = splits.verify_connected_split(parts["train"], parts["test"], full)
                m = meta[name]
                topo, realized = m["topology"], m["realized"]
                axis = {
                    "arm": arm, "cell": name, "dir": str(outdir.relative_to(ROOT)),
                    "family": fam_name, "V": topo["n"], "E": topo["m"],
                    "beta": topo["beta"], "R_target": m["r_target"],
                    "R_declared": realized["R_declared"], "R_used": realized["R_used"],
                    "beta_over_R": topo["beta"] / realized["R_used"],
                    "E_over_R": topo["m"] / realized["R_used"],
                    "n_train": len(parts["train"]), "n_test": len(parts["test"]),
                }
                manifest = {
                    "identity": {"family": fam_name, "family_params": fam_kwargs,
                                 "topo_seed": 0, "label_seed": 0, "split_seed": 0, "arm": arm},
                    "axis": axis, "topology": topo, "realized": realized,
                    "violations": m["violations"], "stats": res["stats"],
                    "test_classes": [
                        {"triple": list(tr), "class": c, "participation": part}
                        for tr, c, part in zip(parts["test"], res["test_classes"],
                                               res["participation"])],
                    "invariant_problems": problems,
                }
                (outdir / "dose_manifest.json").write_text(json.dumps(manifest, indent=1))
                rows.append(axis)
                flag = "OK" if not problems else f"!! {len(problems)} invariant problems"
                print(f"  {arm}_{name}: V={axis['V']} E={axis['E']} beta={axis['beta']} "
                      f"R={axis['R_used']:4d} beta/R={axis['beta_over_R']:7.3f} "
                      f"E/R={axis['E_over_R']:7.3f} test={axis['n_test']}  [{flag}]",
                      flush=True)
        if rows:
            outbase.mkdir(parents=True, exist_ok=True)
            (outbase / "dose_index.json").write_text(json.dumps(rows, indent=1))
        return rows


# --------------------------------------------------------------------- #
class SymmetricDial(Dial):
    """The symmetric-relation degeneracy (sec:res-residual, T5):
    score(h,r,t)=score(t,r,h) can't be satisfied by one translational
    vector. `method="add"` (default) adds a symmetric role to ladder cells
    and shows it craters; `method="split"` post-processes those cells,
    splitting each symmetric relation into a directed pair by canonical
    endpoint order (mode="directional", the ablation -- does the role
    recover once it's an ordinary inverse pair?) or a frequency-matched
    random 2-way split that keeps the shared-direction demand intact
    (mode="matched", the control)."""
    name = "symmetric"

    LADDER = ("tree", "outer", "serpar", "grid", "triflip", "apol", "bipart")

    def run(self, method: str = "add", **kwargs) -> list[dict]:
        if method == "add":
            return self._run_add(**kwargs)
        if method == "split":
            return self._run_split(**kwargs)
        raise ValueError(f"unknown method {method!r}")

    def _run_add(self, names=None, rho_sym: float = 0.05, n_sym: int = 2,
                test_frac: float = 0.1) -> list[dict]:
        from . import suite
        names = names or self.LADDER
        root = KGS / "sym_variant"
        rows = []
        for name in names:
            base = suite.cell(name)
            knobs = Knobs(rho_sym=rho_sym, rho_inv=0.05, rho_card=0.15, phi=0.0)
            sig = Signature(n_background=base.n_background, n_sym=n_sym, n_inv=2,
                            n_card_1n=1, n_card_n1=1, n_card_nn=1)
            outdir = root / f"{name}_sym"
            manifest = generate_dataset(
                base.family(), knobs, sig, topo_seed=base.gen_seed,
                label_seed=base.gen_seed, outdir=str(outdir),
                cf_target=None, test_frac=test_frac)
            topo, realized = manifest["topology"], manifest["realized"]
            rows.append({"name": f"{name}_sym", **topo})
            print(f"{name}_sym: beta={topo['beta']} R_used={realized['R_used']} "
                  f"beta/R={topo['beta'] / realized['R_used']:.2f} "
                  f"rho_sym_realized={realized.get('rho_sym', 0.0)} "
                  f"n_train={manifest['splits']['n_train']} -> {outdir}")
        return rows

    def _process_cell(self, src: Path, dst: Path, mode: str) -> dict:
        dst.mkdir(parents=True, exist_ok=True)
        splitter = _SYM_SPLITTERS[mode]
        n_sym = 0
        for fname in ("full_graph.txt", "train.txt", "test.txt"):
            src_f = src / fname
            if not src_f.exists():
                continue
            triples = [tuple(l.rstrip("\n").split("\t")) for l in open(src_f) if l.strip()]
            n_sym += sum(1 for _, r, _ in triples if r.startswith("rS"))
            _write_triples(dst / fname, splitter(triples))
        for sidecar in ("manifest.json", "pattern_registry.json"):
            if (src / sidecar).exists():
                shutil.copy(src / sidecar, dst / sidecar)
        return {"n_sym_triples": n_sym}

    def _run_split(self, src_dir=None, cells=None, mode: str = "directional") -> list[dict]:
        src_dir = Path(src_dir) if src_dir else KGS / "sym_variant"
        suffix = "" if mode == "directional" else f"_{mode}"
        out_root = KGS / f"symsplit{suffix}"
        names = list(cells) if cells else sorted(
            p.name for p in src_dir.iterdir()
            if p.is_dir() and (p / "full_graph.txt").exists())
        if not names:
            sys.exit(f"no sym-bearing cells found under {src_dir} "
                     "(run method='add' first)")
        rows = []
        for name in names:
            src = src_dir / name
            if not (src / "full_graph.txt").exists():
                print(f"{name}: no full_graph.txt under {src}, skipping")
                continue
            info = self._process_cell(src, out_root / name, mode=mode)
            rows.append({"name": name, **info})
            tag = "no rS relations (nothing split)" if info["n_sym_triples"] == 0 \
                else f"{info['n_sym_triples']} symmetric triples split ({mode})"
            print(f"{name}: {tag} -> {out_root / name}")
        return rows


def _write_triples(path: Path, rows) -> None:
    with open(path, "w") as f:
        for h, r, t in rows:
            f.write(f"{h}\t{r}\t{t}\n")


def _split_directional(triples):
    out = []
    for h, r, t in triples:
        if r.startswith("rS"):
            out.append((h, f"{r}_fwd", t) if h < t else (h, f"{r}_rev", t))
        else:
            out.append((h, r, t))
    return out


def _split_matched(triples, seed=0):
    """Frequency-matched control: each rS is split into rS_a/rS_b by a fair
    coin per unordered pair (both directions keep the same label), so
    vocabulary size and per-label frequency change identically to the
    directional split but the shared-direction demand survives."""
    out = []
    for h, r, t in triples:
        if r.startswith("rS"):
            key = f"{seed}|{r}|{min(h, t)}|{max(h, t)}".encode()
            bit = hashlib.blake2b(key, digest_size=8).digest()[0] & 1
            out.append((h, f"{r}_{'a' if bit else 'b'}", t))
        else:
            out.append((h, r, t))
    return out


_SYM_SPLITTERS = {"directional": _split_directional, "matched": _split_matched}


DIALS = {cls.name: cls for cls in
         (VocabularySweepDial, SubdivisionDial, RAxisDial, SymmetricDial)}
