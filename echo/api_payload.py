"""Turn a pipeline Report into the JSON the React frontend renders.

One payload holds everything for one analysis: window timeline, every cluster's
scores, reasons, activity raster, interaction-graph layout, evidence posts and
account table. All numbers are plain Python types (no NaN), so it is valid JSON.
"""
import math

import networkx as nx
import numpy as np

TRUTH_LABELS = {
    "cib": "Campaign run with fake or bought accounts",
    "grassroots": "Genuine people reacting to an event",
    "paid": "Paid real people following a script",
    "genuine": "Independent organic accounts",
    "bot": "Bot accounts",
}
EXPECTED = {  # verdicts that count as correct for each synthetic ground truth
    "cib": ["CIB - escalate"],
    "grassroots": ["Grassroots movement"],
    "paid": ["CIB - escalate", "Needs human review"],
    "genuine": ["Organic activity"],
}
METRIC_KEYS = ["n_posts", "synchrony", "z_sync", "tightness", "tight_excess", "mean_cosine",
               "z_content", "coherence", "template_hashtags", "density", "internal_repost_share",
               "reciprocity", "amplification_gini", "co_link_share", "z_net", "frac_anomalous",
               "frac_profile_anomalous", "frac_rhythm_anomalous", "ooc_excess",
               "creation_spread_days", "username_template_share", "no_avatar_share", "homogeneity",
               "profile_coverage", "history_coverage"]


def _num(x, nd=4):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, nd)


def _bin_size(t0, t1, max_bins=240):
    span = max(t1 - t0, 60)
    minutes = math.ceil(span / 60 / max_bins)
    return 60 * max(1, minutes)


def _graph(report, members, max_edges):
    G = report.graph
    if G is None:
        return {"nodes": [], "edges": []}
    sub = G.subgraph([m for m in members if m in G])
    if sub.number_of_nodes() == 0:
        return {"nodes": [], "edges": []}
    edges = sorted(sub.edges(data="weight"), key=lambda e: -(e[2] or 0))[:max_edges]
    # lay out the whole subgraph (so weakly linked accounts stay close), draw only the strongest edges
    pos = nx.spring_layout(sub, seed=1, weight="weight", iterations=80)
    order = list(pos.keys())
    xy = np.array([pos[n] for n in order])
    lo, hi = np.percentile(xy, 3, axis=0), np.percentile(xy, 97, axis=0)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    xy = np.clip((xy - lo) / span, -0.04, 1.04)
    xy = (xy + 0.04) / 1.08
    index = {n: i for i, n in enumerate(order)}
    nodes = [{"id": n, "x": _num(xy[i, 0], 3), "y": _num(xy[i, 1], 3)} for i, n in enumerate(order)]
    return {"nodes": nodes, "edges": [[index[a], index[b], _num(w, 2)] for a, b, w in edges]}


def build_payload(report, source="", max_edges=900, max_accounts=400):
    meta = dict(report.meta)
    t0, t1 = int(meta["t0"]), int(meta["t1"])
    bin_sec = _bin_size(t0, t1)
    n_bins = max(1, math.ceil((t1 - t0) / bin_sec))
    out = {
        "meta": {"t0": t0, "t1": t1, "window_minutes": _num((t1 - t0) / 60, 1),
                 "n_posts": int(meta.get("n_posts", 0)), "n_accounts": int(meta.get("n_accounts", 0)),
                 "n_clusters": int(meta.get("n_clusters", 0)), "seconds": _num(meta.get("seconds", 0), 1),
                 "modes": meta.get("modes", {}), "source": source},
        "timeline": {"bin_sec": bin_sec, "total": [0] * n_bins},
        "clusters": [],
    }
    if report.activity is not None:
        _, A, a_t0, a_bin = report.activity
        per_bin = A.sum(0)
        starts = a_t0 + np.arange(len(per_bin)) * a_bin
        idx = np.clip((starts - t0) // bin_sec, 0, n_bins - 1).astype(int)
        out["timeline"]["total"] = np.bincount(idx, weights=per_bin, minlength=n_bins).astype(int).tolist()

    for c in report.clusters:
        p = c.posts if c.posts is not None else None
        lane = [0] * n_bins
        raster = {"rows": 0, "points": []}
        if p is not None and len(p):
            b = np.clip((p.ts.to_numpy() - t0) // bin_sec, 0, n_bins - 1).astype(int)
            lane = np.bincount(b, minlength=n_bins).astype(int).tolist()
            first = p.groupby("account_id").ts.min().sort_values()
            row = {a: i for i, a in enumerate(first.index)}
            raster = {"rows": len(row), "points": [
                [_num((ts - t0) / 60, 2), row[a], int(rp is not None)]
                for ts, a, rp in zip(p.ts.to_numpy(), p.account_id.to_numpy(), p.repost_of.to_numpy())]}

        g = _graph(report, c.accounts, max_edges)
        table = c.account_table
        if table is not None:
            for node in g["nodes"]:
                node["anomaly"] = _num(table.anomaly.get(node["id"], 0), 2)
                node["username"] = str(table.username.get(node["id"], ""))
            t = table.sort_values("anomaly", ascending=False).head(max_accounts)
            accounts = [{"account_id": str(a), "username": str(r.username),
                         "created": str(r.created_at.date()) if hasattr(r.created_at, "date") else str(r.created_at),
                         "followers": int(r.followers), "following": int(r.following),
                         "avatar": bool(r.has_avatar), "profile": _num(r.profile_anomaly, 2),
                         "rhythm": _num(r.rhythm_anomaly, 2), "anomaly": _num(r.anomaly, 2)}
                        for a, r in t.iterrows()]
        else:
            accounts = []

        out["clusters"].append({
            "id": c.cluster_id, "n_accounts": c.n_accounts, "n_posts": int(c.metrics.get("n_posts", 0)),
            "C": _num(c.C), "A": _num(c.A), "verdict": c.verdict, "signals": list(c.signals),
            "truth": c.truth, "truth_label": TRUTH_LABELS.get(c.truth) if c.truth else None,
            "expected": EXPECTED.get(c.truth) if c.truth else None,
            "metrics": {k: _num(c.metrics.get(k)) for k in METRIC_KEYS},
            "lane": lane, "raster": raster, "graph": g,
            "evidence": [{"account_id": str(e["account_id"]), "text": str(e["text"]),
                          "weight": _num(e["weight"], 3)} for e in c.evidence_posts],
            "accounts": accounts,
        })
    return out
