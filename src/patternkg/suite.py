"""The default cell matrix: one dataset per planar family at its severest
per-relation cyclic load (background-relation count tuned so beta/R is high
for the cyclic families, none for the tree control), spanning the
minor-exclusion ladder from beta=0 up to K4-saturated. Plus one cell outside
that ladder (`hubstar`) for isolating beta from hub/cardinality structure
instead -- see families.py's HubStar docstring.

_FAMILY_SPECS: name -> (family class name (see families.FAMILIES), fixed
family-specific knobs that --n-nodes doesn't touch (e.g. outerplanar's
chord_frac, triangulated_flip's flips_per_edge), n_background (the realized
relation vocabulary size at rho_inv=0.05, rho_card=0.15 patterned mass)).
"""

from dataclasses import dataclass

from .families import FAMILIES
from .labeling import Knobs, Signature

DEFAULT_N_NODES = 1000
DEFAULT_GEN_SEED = 0

_FAMILY_SPECS = {
    "tree":    ("tree", {}, 20),
    "outer":   ("outerplanar", {"chord_frac": 1.0}, 5),
    "serpar":  ("series_parallel", {}, 5),
    "grid":    ("grid", {}, 9),
    "triflip": ("triangulated_flip", {"flips_per_edge": 10}, 26),
    "apol":    ("apollonian", {}, 26),
    "bipart":  ("planar_bipartite", {}, 10),
    # not part of the beta/R ladder above -- same topology as `apol` (K4-
    # saturated Apollonian stacking) but with n_background pushed down to
    # the concentrated-load regime (`load_sweep_apol`'s nbg=5 checkpoint
    # already showed this crashes TransE to ~0.36 while ComplEx holds
    # ~0.89 -- a sharper gap than any of the 7-family ladder cells above).
    # Demonstrates that beta/R concentration, not planarity/minor-exclusion,
    # is the lever that most clearly separates closure-constrained from
    # bilinear/rotational models. Regenerated here (not reused from
    # load_sweep_apol) so it uses the default cells' own phi=0.0 structured
    # labeling instead of the load-sweep script's phi=1.0.
    "apol_hard": ("apollonian", {}, 5),
    # not part of the beta/R ladder above -- HubStar isolates beta from
    # hub/cardinality structure instead (see families.py's HubStar
    # docstring). A small n_hubs starves the secondary-hub pool relative to
    # n_nodes and saturates rho_card_ceiling at 1.0 well before the target
    # beta; secondary_hub_frac is fixed, extra_chords (the beta dial)
    # scales with --n-nodes in _family_kwargs.
    "hubstar": ("hub_star", {"n_hubs": 80, "secondary_hub_frac": 0.2}, 26),
}


def _family_kwargs(family_name: str, fixed: dict, n_nodes: int) -> dict:
    """Map the single --n-nodes knob onto each family's own constructor
    signature: Grid takes rows/cols (nearest square with rows*cols close to
    n_nodes), SeriesParallel takes target_n, HubStar additionally scales its
    beta dial (extra_chords) with n_nodes, everything else takes n."""
    if family_name == "grid":
        side = round(n_nodes ** 0.5)
        return {"rows": side, "cols": side, **fixed}
    if family_name == "series_parallel":
        return {"target_n": n_nodes, **fixed}
    if family_name == "hub_star":
        return {"n": n_nodes, "extra_chords": n_nodes, **fixed}
    return {"n": n_nodes, **fixed}


def _dir_name(cell_name: str, family_name: str, kwargs: dict, gen_seed: int) -> str:
    """KGs/synthetic_planar/<dir_name>/. Always shows the realized node
    count (or grid's rows/cols), so a non-default --n-nodes is visible by
    construction; gen_seed is appended only when it differs from
    DEFAULT_GEN_SEED, so the default cells keep their plain names."""
    if family_name == "grid":
        base = f"{cell_name}_r{kwargs['rows']}_c{kwargs['cols']}"
    else:
        base = f"{cell_name}_n{kwargs.get('n', kwargs.get('target_n'))}"
    if family_name == "outerplanar":
        base += f"_cf{kwargs['chord_frac']}"
    elif family_name == "triangulated_flip":
        base += f"_fpe{kwargs['flips_per_edge']}"
    elif family_name == "hub_star":
        base += f"_ec{kwargs['extra_chords']}"
    if gen_seed != DEFAULT_GEN_SEED:
        base += f"_s{gen_seed}"
    return base


@dataclass(frozen=True)
class Cell:
    name: str
    dir_name: str
    family_name: str
    family_kwargs: dict
    n_background: int
    gen_seed: int = DEFAULT_GEN_SEED

    def family(self):
        return FAMILIES[self.family_name](**self.family_kwargs)

    def knobs(self) -> Knobs:
        return Knobs(rho_sym=0.0, rho_inv=0.05, rho_card=0.15, phi=0.0)

    def signature(self) -> Signature:
        return Signature(n_background=self.n_background, n_sym=0, n_inv=2,
                         n_card_1n=1, n_card_n1=1, n_card_nn=1)


def cell(name: str, n_nodes: int = DEFAULT_N_NODES,
        gen_seed: int = DEFAULT_GEN_SEED) -> Cell:
    """One cell's full spec. gen_seed drives both topology sampling and
    labeling (a single generation seed; pipeline.generate_dataset also
    accepts independent topo_seed/label_seed if a caller needs that)."""
    family_name, fixed, n_background = _FAMILY_SPECS[name]
    kwargs = _family_kwargs(family_name, fixed, n_nodes)
    dir_name = _dir_name(name, family_name, kwargs, gen_seed)
    return Cell(name=name, dir_name=dir_name, family_name=family_name,
               family_kwargs=kwargs, n_background=n_background, gen_seed=gen_seed)


def cell_names() -> list[str]:
    return list(_FAMILY_SPECS)
