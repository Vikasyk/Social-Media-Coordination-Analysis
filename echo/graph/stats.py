"""Network signals for a group of accounts (cluster or random baseline group)."""
import numpy as np
import pandas as pd


class NetworkIndex:
    """Precomputed lookups so stats for many groups are fast."""

    def __init__(self, posts_win: pd.DataFrame, G):
        self.G = G
        owner = posts_win.set_index("post_id").account_id
        rp = posts_win.dropna(subset=["repost_of"])
        self.reposts = pd.DataFrame({"src": rp.account_id.to_numpy(),
                                     "dst": rp.repost_of.map(owner).to_numpy()}).dropna()
        u = posts_win[["account_id", "urls"]].explode("urls").dropna(subset=["urls"])
        self.url_posts = u
        self.url_accounts = u.groupby("urls").account_id.agg(set).to_dict()
        self.posts_per_account = posts_win.groupby("account_id").size()

    def stats(self, members):
        S = set(members)
        n = len(S)
        if n < 2:
            return {"density": 0.0, "internal_repost_share": 0.0, "reciprocity": 0.0,
                    "amplification_gini": 0.0, "co_link_share": 0.0, "raw": 0.0}
        sub = self.G.subgraph([m for m in S if m in self.G])
        density = sub.number_of_edges() / (n * (n - 1) / 2)

        r = self.reposts[self.reposts.src.isin(S)]
        internal = r[r.dst.isin(S) & (r.src != r.dst)]
        internal_share = len(internal) / len(r) if len(r) else 0.0
        pairs = set(zip(internal.src, internal.dst))
        recip = (sum((b, a) in pairs for a, b in pairs) / len(pairs)) if pairs else 0.0
        received = internal.dst.value_counts().reindex(list(S), fill_value=0).to_numpy(float)
        gini = _gini(received) if received.sum() > 0 else 0.0

        up = self.url_posts[self.url_posts.account_id.isin(S)]
        if len(up):
            shared = up.urls.map(lambda u: len(self.url_accounts[u] & S) >= 2)
            posts_total = self.posts_per_account.reindex(list(S), fill_value=0).sum()
            co_link = float(shared.sum() / max(posts_total, 1))
        else:
            co_link = 0.0
        raw = float(np.mean([density, internal_share, co_link]))
        return {"density": float(density), "internal_repost_share": float(internal_share),
                "reciprocity": float(recip), "amplification_gini": float(gini),
                "co_link_share": co_link, "raw": raw}


def _gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)
