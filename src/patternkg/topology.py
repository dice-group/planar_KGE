"""Cheap topology stats: cyclic load (beta) and the hub list cardinality
patterns are placed on. Replaces the full motif inventory (triangle packing,
K4 census) from the original framework — not needed once composition/
transitive pattern injection is dropped (see labeling.py)."""

import networkx as nx

K_MIN_HUB = 4


def analyze(G: nx.Graph) -> dict:
    n, m = G.number_of_nodes(), G.number_of_edges()
    beta = m - n + nx.number_connected_components(G)
    degs = dict(G.degree())
    hubs = [v for v, d in degs.items() if d >= K_MIN_HUB]
    return {"n": n, "m": m, "beta": beta, "beta_over_m": round(beta / m, 4) if m else 0.0,
            "hubs": hubs}
