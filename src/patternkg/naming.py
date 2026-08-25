"""Single source of truth for identifiers.

Scheme (fixed-width, sortable, grep-able):
  entities            e00000, e00001, ...
  background rels     rB000, rB001, ...
  symmetric rels      rS00, rS01, ...
  inverse pairs       rI00 / rI00_inv
  cardinality rels    r1N00 (one-to-many), rN100 (many-to-one), rNN00 (many-to-many)
"""


def entity(i: int) -> str:
    return f"e{i:05d}"


def rel_background(i: int) -> str:
    return f"rB{i:03d}"


def rel_symmetric(i: int) -> str:
    return f"rS{i:02d}"


def rel_inverse(i: int) -> tuple:
    return f"rI{i:02d}", f"rI{i:02d}_inv"


def rel_cardinality(kind: str, i: int) -> str:
    assert kind in ("1N", "N1", "NN")
    return f"r{kind}{i:02d}"


def role_of(rel: str) -> str:
    """Recover the declared pattern role from a relation name alone (the
    prefix scheme above is deliberately self-describing for exactly this).
    Single source of truth for splits.py's per-role test-set breakdown and
    evaluation/evaluator.py's per-role MRR breakdown / diagnostics."""
    if rel.startswith("rB"):
        return "background"
    if rel.startswith("rS"):
        return "symmetric"
    if rel.startswith("rI"):
        return "inverse"
    if rel.startswith(("r1N", "rN1", "rNN")):
        return "cardinality"
    return "other"
