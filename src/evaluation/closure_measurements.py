#!/usr/bin/env python3
"""closure_measurements.py -- per-trained-checkpoint residual and relation-norm
measurement.

residual epsilon.  The actual residual distribution ||T_r(h) - t|| over
    the training triples. Only the transport geometries have a residual at
    all; DistMult/ComplEx are skipped by construction (untargeted scores).

relation norms.  Per relation ||r|| (or the model's equivalent tensor --
    see the convention table below), normalised within a run so models are
    comparable.

dicee parameter conventions (checked against dicee 0.3.3 sources; getting these
wrong silently measures the wrong tensor):
  TransE   relation_embeddings            = r
  TransH   relation_embeddings            = w_r, the UNIT-NORM hyperplane normal
           relation_normal_translations   = r_d, the in-hyperplane translation
  MuRE     relation_embeddings            = D_r, the diagonal scaling
           relation_translations          = r
  RotatE   relation_embeddings            = phases theta, |r_j| = 1 by
                                            construction, so ||r|| is pinned
                                            and only the residual is meaningful
"""
import torch


# ----------------------------------------------------------------- checkpoints
def load_state(run):
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    return ck if isinstance(ck, dict) else ck.state_dict()


def idx_map(path, key_col=1):
    """dicee writes '<idx>,<name>' with a header line."""
    out = {}
    with open(path) as f:
        next(f)
        for line in f:
            idx, name = line.rstrip("\n").split(",", 1)
            out[name] = int(idx)
    return out


def transport_residuals(model, state, triples, self_candidate=False):
    """||T_r(h) - t|| per training triple, in the geometry's own metric.

    With self_candidate=True the tail is replaced by the head, giving
    ||T_r(h) - h||: the score the query's own entity receives as a candidate
    answer.  For an additive transport this reduces to ||r||, but
    for RotatE and MuRE it depends on h, so the general form is the one that
    can be compared across geometries.
    """
    E = state["entity_embeddings.weight"]
    h, r, t = triples[:, 0], triples[:, 1], triples[:, 2]
    if self_candidate:
        t = h
    eh, et = E[h], E[t]
    if model == "TransE":
        pred = eh + state["relation_embeddings.weight"][r]
    elif model == "TransH":
        w = torch.nn.functional.normalize(state["relation_embeddings.weight"], dim=1)[r]
        rd = state["relation_normal_translations.weight"][r]
        # project both endpoints onto the relation hyperplane, then translate
        eh = eh - (w * eh).sum(1, keepdim=True) * w
        et = et - (w * et).sum(1, keepdim=True) * w
        pred = eh + rd
    elif model == "MuRE":
        pred = eh * state["relation_embeddings.weight"][r] \
            + state["relation_translations.weight"][r]
    elif model == "RotatE":
        # RotatE stores an entity as [real (d/2) | imag (d/2)] and rotates
        # with ent_emb[:, :half] / ent_emb[:, half:] (kge_models/models.py,
        # RotatE._rotate). An interleaved 0::2/1::2 split has the same shape
        # and raises nothing, but pairs the wrong components and puts the
        # residual at the entity scale for a model that fits the graph --
        # fixed here.
        theta = state["relation_embeddings.weight"][r]
        half = eh.shape[1] // 2
        hre, him = eh[:, :half], eh[:, half:]
        c, s = torch.cos(theta), torch.sin(theta)
        pred = torch.cat((hre * c - him * s, hre * s + him * c), dim=1)
    else:
        return None
    return torch.linalg.norm(pred - et, dim=1)


def entity_scale(model, state, triples):
    """Per-triple length scale of the space the residual is measured in.

    For every geometry but TransH this is the global entity scale: the mean
    distance of an entity embedding from the entity centroid. TransH's
    residual, however, lives in the relation's hyperplane -- transport_
    residuals projects both endpoints -- so it is measured in d-1 dimensions
    and is smaller by construction. Normalising it by the *unprojected*
    scale therefore deflates TransH's relative residual twice over (the
    hyperplane is also where its embeddings are smaller). We instead give
    each triple the scale of the entity cloud projected onto its own
    relation's hyperplane, which is the space its residual is measured in,
    making the ratio comparable with the other transports.
    """
    E = state["entity_embeddings.weight"]
    if model != "TransH":
        s = float(torch.linalg.norm(E - E.mean(0), dim=1).mean())
        return torch.full((len(triples),), s), s
    w = torch.nn.functional.normalize(state["relation_embeddings.weight"], dim=1)
    scales = torch.empty(len(w))
    for i in range(len(w)):
        Ep = E - (E @ w[i]).unsqueeze(1) * w[i]
        scales[i] = torch.linalg.norm(Ep - Ep.mean(0), dim=1).mean()
    return scales[triples[:, 1]], float(scales.mean())


def relation_norms(model, state):
    if model == "TransH":
        W = state["relation_normal_translations.weight"]
    elif model == "MuRE":
        W = state["relation_translations.weight"]
    else:
        W = state["relation_embeddings.weight"]
    return torch.linalg.norm(W, dim=1).numpy()
