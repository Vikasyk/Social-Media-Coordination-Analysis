"""ECHO end-to-end pipeline.

    pipe = EchoPipeline.load()                 # loads trained engines from models/
    report = pipe.run(posts, accounts, t0, t1) # one topic, one time window
    print(report.frame())

Stages: validate -> window -> text embeddings -> account graph -> candidate clusters
        -> per-account scores (profile AE, rhythm LSTM) -> per-cluster coordination
        statistics vs random same-topic groups -> fusion -> 2x2 verdict -> explanation.
"""
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import load_config, resolve
from .engines.authenticity import AuthenticityEngine
from .engines.content import ContentEngine
from .engines.temporal import TemporalEngine
from .features.profile import group_homogeneity, profile_features
from .features.temporal import (activity_matrix, dilate, history_sequences, posting_rate_change,
                                synchrony, template_hashtag_share, tightness)
from .features.text import get_encoder, mean_pairwise_cosine
from .graph.build import build_account_graph
from .graph.cluster import candidate_clusters
from .graph.stats import NetworkIndex
from .ingest.schema import validate_accounts, validate_posts
from .scoring.baseline import GroupSampler, z_score
from .scoring.explain import explain
from .scoring.fusion import FusionNeuron, authenticity_score, classify


@dataclass
class ClusterResult:
    cluster_id: str
    accounts: list
    C: float
    A: float
    verdict: str
    metrics: dict
    signals: list
    evidence_posts: list
    evidence_accounts: list
    truth: str = None
    posts: pd.DataFrame = field(default=None, repr=False)
    account_table: pd.DataFrame = field(default=None, repr=False)

    @property
    def n_accounts(self):
        return len(self.accounts)

    def to_dict(self, include_accounts=False):
        d = {"cluster_id": self.cluster_id, "n_accounts": self.n_accounts,
             "n_posts": int(self.metrics.get("n_posts", 0)), "coordination": round(self.C, 4),
             "authenticity": round(self.A, 4), "verdict": self.verdict, "truth": self.truth,
             "top_signals": self.signals, "evidence_posts": self.evidence_posts,
             "evidence_accounts": self.evidence_accounts,
             "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.metrics.items()}}
        if include_accounts:
            d["accounts"] = self.accounts
        return d


class Report:
    def __init__(self, clusters, meta, graph=None, activity=None):
        self.clusters, self.meta, self.graph, self.activity = clusters, meta, graph, activity

    def frame(self):
        rows = [{"cluster": c.cluster_id, "accounts": c.n_accounts, "posts": c.metrics.get("n_posts"),
                 "C": round(c.C, 3), "A": round(c.A, 3), "verdict": c.verdict, "truth": c.truth,
                 "top signal": c.signals[0] if c.signals else ""} for c in self.clusters]
        return pd.DataFrame(rows)

    def cluster(self, cid):
        return next(c for c in self.clusters if c.cluster_id == cid)

    def to_dict(self):
        return {"meta": self.meta, "clusters": [c.to_dict() for c in self.clusters]}


class EchoPipeline:
    def __init__(self, cfg=None, authenticity=None, temporal=None, content=None, fusion=None,
                 encoder=None):
        self.cfg = cfg or load_config()
        self.authenticity, self.temporal = authenticity, temporal
        self.content = content or ContentEngine(None)
        self.fusion = fusion or FusionNeuron()
        self.encoder = encoder or get_encoder(self.cfg["features"]["encoder"])

    @classmethod
    def load(cls, models_dir=None, cfg=None, encoder=None):
        cfg = cfg or load_config()
        d = resolve(models_dir or cfg["paths"]["models"])
        encoder = encoder or get_encoder(cfg["features"]["encoder"])
        auth = AuthenticityEngine.load(d) if (d / "authenticity.json").exists() else None
        temp = TemporalEngine.load(d) if (d / "temporal.json").exists() else None
        content = ContentEngine.load(d, encoder.name)
        return cls(cfg, auth, temp, content, FusionNeuron.load(d), encoder)

    def modes(self):
        return {"authenticity": self.authenticity.mode if self.authenticity else "missing",
                "temporal": self.temporal.mode if self.temporal else "missing",
                "content": self.content.mode, "encoder": self.encoder.name,
                "fusion": "trained" if self.fusion.meta.get("trained") else "default weights"}

    # ------------------------------------------------------------------ main entry point
    def run(self, posts, accounts, t0=None, t1=None, log=print, extra_groups=None):
        """extra_groups: optional extra lists of account_ids to score (e.g. random groups
        used as negatives when training the fusion neuron). They get ids R01, R02, ..."""
        T = time.time()
        fc, gc, bc, dc = (self.cfg[k] for k in ("features", "graph", "baseline", "decision"))
        posts = validate_posts(posts)
        accounts = validate_accounts(accounts)
        t0 = int(posts.ts.min()) if t0 is None else int(t0)
        t1 = int(posts.ts.max()) + 1 if t1 is None else int(t1)
        win = posts[(posts.ts >= t0) & (posts.ts < t1)].reset_index(drop=True)
        meta = {"t0": t0, "t1": t1, "n_posts": int(len(win)), "modes": self.modes()}
        if win.empty:
            return Report([], meta)
        pool = win.account_id.unique()
        # an account "has a profile" only if the table actually tells us something about it
        has_prof = ((accounts.username.str.len() > 0) | (accounts.followers > 0) |
                    (accounts.following > 0) | (accounts.post_count > 0))
        known = set(accounts.account_id[has_prof])
        present = set(accounts.account_id)
        missing = [a for a in pool if a not in present]
        if missing:
            accounts = pd.concat([accounts, validate_accounts(pd.DataFrame({"account_id": missing}))],
                                 ignore_index=True)
        log(f"[1/5] window: {len(win)} posts from {len(pool)} accounts")

        # text embeddings (posts with text; empty reposts are skipped)
        txt = win[win.text.str.strip().str.len() > 0]
        E = self.encoder.encode(txt.text.tolist())
        txt_rows = txt.reset_index()  # 'index' = row in win
        log(f"[2/5] embedded {len(E)} posts with '{self.encoder.name}'")

        # graph and clusters
        G = build_account_graph(win, gc["dt_sec"], gc["min_weight"], gc["max_group"],
                                txt.account_id.to_numpy() if gc["use_text_edges"] else None,
                                E if gc["use_text_edges"] else None, gc["text_sim"])
        clusters = candidate_clusters(G, gc["min_cluster"], gc["resolution"], gc["seed"])
        log(f"[3/5] graph: {G.number_of_nodes()} accounts, {G.number_of_edges()} edges -> "
            f"{len(clusters)} candidate clusters")

        # per-account scores
        acc_pool = accounts.set_index("account_id").loc[pool].reset_index()
        Fp = profile_features(acc_pool, t0)
        prof = self.authenticity.scores(Fp.to_numpy()) if self.authenticity else np.zeros(len(pool))
        Xh, Lh, _ = history_sequences(posts, pool, t0, fc["history_len"], fc["min_history"])
        rhythm = self.temporal.scores(Xh, Lh, fc["min_history"]) if self.temporal else np.zeros(len(pool))
        ooc = posting_rate_change(posts, pool, t0, t1)
        known_mask = np.array([a in known for a in pool])
        hist_mask = Lh >= fc["min_history"]
        acc_scores = pd.DataFrame({"profile_anomaly": np.where(known_mask, prof, np.nan),
                                   "rhythm_anomaly": np.where(hist_mask, rhythm, np.nan),
                                   "rate_change": ooc}, index=pd.Index(pool, name="account_id"))
        acc_scores["anomaly"] = acc_scores[["profile_anomaly", "rhythm_anomaly"]].max(1, skipna=True)
        acc_scores["known_profile"] = known_mask
        acc_scores["has_history"] = hist_mask
        pool_ooc_median = float(np.median(ooc))
        log(f"[4/5] scored {len(pool)} accounts (authenticity: {meta['modes']['authenticity']}, "
            f"temporal: {meta['modes']['temporal']})")

        # coordination statistics vs random same-topic groups
        _, Amat = activity_matrix(win, t0, t1, fc["bin_sec"], accounts=pool)
        X = dilate(Amat, fc["tolerance_bins"])
        row = {a: i for i, a in enumerate(pool)}
        text_by_acc = txt.groupby("account_id").indices
        win_by_acc = win.groupby("account_id").indices
        ts_arr, acc_arr = win.ts.to_numpy(), win.account_id.to_numpy()
        NI = NetworkIndex(win, G)
        sampler = GroupSampler(pool, bc["seed"])
        rng = np.random.default_rng(bc["seed"])

        def rows_of(index, accs):
            parts = [index[a] for a in accs if a in index]
            return np.concatenate(parts) if parts else np.zeros(0, int)

        def content_stat(accs):
            r = rows_of(text_by_acc, accs)
            if len(r) > bc["max_posts"]:
                r = rng.choice(r, bc["max_posts"], replace=False)
            return mean_pairwise_cosine(E[r])

        def tight_stat(accs):
            r = rows_of(win_by_acc, accs)
            return tightness(ts_arr[r], acc_arr[r], fc["tight_sec"])

        groups = [(f"C{k + 1:02d}", m) for k, m in enumerate(clusters)]
        groups += [(f"R{j + 1:02d}", [a for a in g if a in row])
                   for j, g in enumerate(extra_groups or [])]
        results = []
        for k, (gid, members) in enumerate(groups):
            if len(members) < 2:
                continue
            idx = np.array([row[a] for a in members])
            draws = sampler.draws(len(members), bc["n_draws"])
            slow = draws[:bc["n_draws_slow"]]
            m = {"n_accounts": len(members), "tight_sec": fc["tight_sec"]}
            sync = synchrony(X[idx])
            m["synchrony"] = sync
            m["z_sync"] = z_score(sync, [synchrony(X[d]) for d in draws], 0.01)

            tr = rows_of(text_by_acc, members)
            ca = self.content.analyse(E[tr], seed=k)
            m["mean_cosine"], m["coherence"] = ca["mean_cosine"], ca["coherence"]
            m["z_content"] = z_score(ca["mean_cosine"], [content_stat(pool[d]) for d in draws], 0.01)

            tight = tight_stat(members)
            m["tightness"] = tight
            m["tight_excess"] = tight - float(np.mean([tight_stat(pool[d]) for d in slow]))

            ns = NI.stats(members)
            m.update({k2: v for k2, v in ns.items() if k2 != "raw"})
            m["network_raw"] = ns["raw"]
            m["z_net"] = z_score(ns["raw"], [NI.stats(pool[d])["raw"] for d in slow], 0.02)

            wr = rows_of(win_by_acc, members)
            m["n_posts"] = int(len(wr))
            m["template_hashtags"] = template_hashtag_share(win.iloc[wr])

            sc = acc_scores.loc[members]
            assessable = sc[sc.known_profile | sc.has_history]
            kn, hi = sc[sc.known_profile], sc[sc.has_history]
            m["profile_coverage"] = float(sc.known_profile.mean())
            m["history_coverage"] = float(sc.has_history.mean())
            m["authenticity_assessed"] = bool(len(assessable))
            m["frac_anomalous"] = float((assessable.anomaly > 1).mean()) if len(assessable) else 0.0
            m["frac_profile_anomalous"] = float((kn.profile_anomaly > 1).mean()) if len(kn) else 0.0
            m["frac_rhythm_anomalous"] = float((hi.rhythm_anomaly > 1).mean()) if len(hi) else 0.0
            m["ooc_excess"] = float(sc.rate_change.median() - pool_ooc_median)
            acc_m = accounts[accounts.account_id.isin(members)]
            acc_known = acc_m[acc_m.account_id.isin(known)]
            hom = group_homogeneity(acc_known) if len(acc_known) >= 2 else \
                {"creation_spread_days": None, "username_template_share": 0.0, "no_avatar_share": 0.0, "h": 0.0}
            m.update({"creation_spread_days": hom["creation_spread_days"],
                      "username_template_share": hom["username_template_share"],
                      "no_avatar_share": hom["no_avatar_share"], "homogeneity": hom["h"]})

            C = self.fusion.predict(m)
            # with no profile and no posting history ECHO cannot judge authenticity: score 0.5,
            # which lands in the human-review band instead of a confident verdict
            A = authenticity_score(m["frac_anomalous"], hom["h"], dc["alpha"]) \
                if m["authenticity_assessed"] else 0.5
            verdict = classify(C, A, dc["tc"], dc["ta"], dc["review_band"])

            top, seen = [], set()
            for i in np.argsort(-ca["weights"]):
                key = txt_rows.text.iloc[tr[i]].strip().lower()
                if key not in seen:
                    seen.add(key)
                    top.append(i)
                if len(top) == 3:
                    break
            ev_posts = [{"post_id": txt_rows.post_id.iloc[tr[i]], "account_id": txt_rows.account_id.iloc[tr[i]],
                         "text": txt_rows.text.iloc[tr[i]][:200], "weight": round(float(ca["weights"][i]), 3)}
                        for i in top] if len(tr) else []
            ev_acc = sc.dropna(subset=["anomaly"]).sort_values("anomaly", ascending=False).head(3)
            ev_accounts = [{"account_id": a, "anomaly": round(float(r.anomaly), 2)} for a, r in ev_acc.iterrows()]

            truth = None
            if "label" in acc_m and acc_m.label.notna().any():
                truth = acc_m.label.dropna().value_counts().index[0]
            table = acc_m.set_index("account_id").join(sc)[
                ["username", "created_at", "followers", "following", "has_avatar",
                 "profile_anomaly", "rhythm_anomaly", "anomaly"]]
            results.append(ClusterResult(gid, list(members), C, A, verdict, m,
                                         explain(m), ev_posts, ev_accounts, truth,
                                         win.iloc[wr].copy(), table))
        meta.update({"n_accounts": int(len(pool)), "n_clusters": len(results),
                     "clustered_accounts": int(sum(len(c) for c in clusters)),
                     "seconds": round(time.time() - T, 1)})
        log(f"[5/5] scored {len(results)} clusters in {meta['seconds']} s")
        return Report(results, meta, G, (pool, Amat, t0, fc["bin_sec"]))
