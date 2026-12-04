"""Account-to-account graph. Edge weight = number of independent 'together' signals.

  co-link    shared the same URL                      +1.0 per URL
  co-repost  reshared the same parent post            +1.0 per parent
  co-timing  same hashtag inside the same dt window   +0.5 per window (two offset grids,
                                                       so a burst on a window edge still counts)
  text       any pair of their posts with cosine >= text_sim   +0.5 (once)

Only edges with weight >= min_weight (default 2 = two independent signals) are kept.
"""
from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np


def _add_pairs(weights, accounts, w=1.0):
    for a, b in combinations(sorted(set(accounts)), 2):
        weights[(a, b)] += w


def _group_pairs(df, key, max_group):
    weights = Counter()
    for _, accs in df.groupby(key, sort=False).account_id:
        u = accs.unique()
        if 2 <= len(u) <= max_group:
            _add_pairs(weights, u)
    return weights


def text_pairs(account_of_row, E, sim=0.9, chunk=2048, max_rows=20000, seed=0):
    """Account pairs that have at least one pair of posts with cosine >= sim."""
    n = len(E)
    rows = np.arange(n)
    if n > max_rows:
        rows = np.sort(np.random.default_rng(seed).choice(n, max_rows, replace=False))
    E, acc = E[rows], np.asarray(account_of_row)[rows]
    pairs = set()
    for s in range(0, len(E), chunk):
        S = E[s:s + chunk] @ E.T
        ii, jj = np.nonzero(S >= sim)
        for i, j in zip(ii + s, jj):
            if i < j and acc[i] != acc[j]:
                a, b = acc[i], acc[j]
                pairs.add((a, b) if a < b else (b, a))
    return pairs


def build_account_graph(posts, dt_sec=60, min_weight=2.0, max_group=300,
                        text_rows=None, embeddings=None, text_sim=0.9):
    """posts: window posts in the unified schema.
    text_rows / embeddings: optional (account_id per row, (n, d) unit-norm array)."""
    link = _group_pairs(posts[["account_id", "urls"]].explode("urls").dropna(subset=["urls"]),
                        "urls", max_group)
    repost = _group_pairs(posts.dropna(subset=["repost_of"]), "repost_of", max_group)

    tags = posts[["account_id", "ts", "hashtags"]].copy()
    tags["hashtags"] = tags.hashtags.map(lambda l: l if len(l) else ["__all__"])
    tags = tags.explode("hashtags")
    timing = Counter()
    grids = []
    for offset in (0, dt_sec // 2):
        tags["slot"] = (tags.ts + offset) // dt_sec
        grids.append(_group_pairs(tags, ["hashtags", "slot"], max_group))
    for k in set(grids[0]) | set(grids[1]):
        timing[k] = 0.5 * max(grids[0].get(k, 0), grids[1].get(k, 0))

    total = Counter()
    for c in (link, repost, timing):
        total.update(c)
    kinds = {}
    for name, c in (("co-link", link), ("co-repost", repost), ("co-timing", timing)):
        for k in c:
            kinds.setdefault(k, []).append(name)
    if embeddings is not None and len(embeddings):
        for k in text_pairs(text_rows, embeddings, text_sim):
            total[k] += 0.5
            kinds.setdefault(k, []).append("text")

    G = nx.Graph()
    G.add_weighted_edges_from((a, b, w) for (a, b), w in total.items() if w >= min_weight)
    for a, b in G.edges:
        G.edges[a, b]["kinds"] = kinds.get((a, b), [])
    return G
