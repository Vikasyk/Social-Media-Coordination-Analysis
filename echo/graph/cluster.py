"""Split the account graph into candidate clusters."""
from networkx.algorithms.community import louvain_communities


def candidate_clusters(G, min_size=5, resolution=1.0, seed=7):
    if G.number_of_edges() == 0:
        return []
    comms = louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    clusters = [sorted(c) for c in comms if len(c) >= min_size]
    return sorted(clusters, key=len, reverse=True)
