"""Timing features.

* activity matrix + synchrony: are accounts active at the SAME clock time? (pairwise)
* tightness: share of posts within a few seconds of another member's post
* history sequences: each account's own recent posting rhythm, for the LSTM
"""
import numpy as np
import pandas as pd

LOG_MAX_GAP = np.log1p(365 * 86400)


def activity_matrix(posts, t0, t1, bin_sec=30, accounts=None):
    """Rows = accounts, columns = time bins on one shared clock."""
    n_bins = max(1, int(np.ceil((t1 - t0) / bin_sec)))
    accounts = posts.account_id.unique() if accounts is None else np.asarray(accounts)
    index = pd.Index(accounts)
    p = posts[(posts.ts >= t0) & (posts.ts < t1)]
    rows = index.get_indexer(p.account_id)
    keep = rows >= 0
    cols = ((p.ts.to_numpy() - t0) // bin_sec).astype(int)
    A = np.zeros((len(index), n_bins), dtype=np.float32)
    np.add.at(A, (rows[keep], cols[keep]), 1)
    return np.asarray(accounts), A


def dilate(A, tolerance_bins=1):
    """Widen each account's activity by +/- k bins so posts that straddle a bin edge still meet."""
    X = A > 0
    out = X.copy()
    for k in range(1, tolerance_bins + 1):
        out[:, k:] |= X[:, :-k]
        out[:, :-k] |= X[:, k:]
    return out.astype(np.float32)


def synchrony(X):
    """Mean pairwise Jaccard overlap of (dilated) active bins. 0 = never together, 1 = always."""
    n = len(X)
    if n < 2:
        return 0.0
    inter = X @ X.T
    size = np.diag(inter)[:, None]
    union = size + size.T - inter
    J = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return float((J.sum() - np.trace(J)) / (n * (n - 1)))


def tightness(ts, acc, tol_sec=10):
    """Share of posts that have a post from a DIFFERENT account within +/- tol_sec."""
    if len(ts) < 2:
        return 0.0
    order = np.argsort(ts, kind="stable")
    ts, acc = np.asarray(ts)[order], np.asarray(acc)[order]
    lo = np.searchsorted(ts, ts - tol_sec, "left")
    hi = np.searchsorted(ts, ts + tol_sec, "right")
    hit = sum(bool((acc[lo[i]:hi[i]] != acc[i]).any()) for i in range(len(ts)))
    return hit / len(ts)


def template_hashtag_share(posts_c, min_accounts=3):
    """Share of posts whose exact ordered hashtag list (2+ tags) is used by many accounts."""
    p = posts_c[posts_c.hashtags.map(len) >= 2]
    if p.empty or posts_c.empty:
        return 0.0
    key = p.hashtags.map(tuple)
    n_acc = p.groupby(key).account_id.nunique()
    common = set(n_acc[n_acc >= min_accounts].index)
    return float(key.isin(common).sum() / len(posts_c))


def history_sequences(posts, account_ids, before_ts, length=64, min_len=8):
    """Each account's last `length` gaps before `before_ts`.
    Features per step: [log1p(gap seconds) / log1p(1 year), sin(hour), cos(hour)].
    Returns X (n, length, 3) right-padded, lengths (n,), valid (n,) bool."""
    ids = list(account_ids)
    X = np.zeros((len(ids), length, 3), dtype=np.float32)
    lengths = np.zeros(len(ids), dtype=np.int64)
    p = posts[posts.ts < before_ts][["account_id", "ts"]]
    p = p[p.account_id.isin(set(ids))].sort_values("ts")
    groups = {a: g.ts.to_numpy() for a, g in p.groupby("account_id")}
    for i, a in enumerate(ids):
        t = groups.get(a)
        if t is None or len(t) < 2:
            continue
        t = t[-(length + 1):].astype(np.float64)
        gaps = np.diff(t)
        hour = ((t[1:] % 86400) / 3600.0) * (2 * np.pi / 24)
        L = len(gaps)
        X[i, :L, 0] = np.log1p(np.maximum(gaps, 0)) / LOG_MAX_GAP
        X[i, :L, 1] = np.sin(hour)
        X[i, :L, 2] = np.cos(hour)
        lengths[i] = L
    return X, lengths, lengths >= min_len


def gap_statistics(X, lengths):
    """Simple non-neural rhythm features (baseline for the LSTM):
    mean/std of log gaps, coefficient of variation, night share (IST), hour entropy."""
    feats = np.zeros((len(X), 5), dtype=np.float32)
    for i, L in enumerate(lengths):
        if L < 2:
            continue
        g = X[i, :L, 0] * LOG_MAX_GAP
        raw = np.expm1(g)
        hours = (np.arctan2(X[i, :L, 1], X[i, :L, 2]) % (2 * np.pi)) * 24 / (2 * np.pi)
        local = (hours + 5.5) % 24
        hist = np.histogram(local, bins=24, range=(0, 24))[0] / L
        nz = hist[hist > 0]
        feats[i] = [g.mean(), g.std(), raw.std() / (raw.mean() + 1e-9),
                    float(((local >= 1) & (local < 7)).mean()), float(-(nz * np.log(nz)).sum())]
    return feats


def posting_rate_change(posts, account_ids, t0, t1, lookback_days=90):
    """log ratio of an account's posting rate inside the window vs its own recent past.
    Large values = out-of-character burst (e.g. a dormant account switched on)."""
    ids = list(account_ids)
    win_h = max((t1 - t0) / 3600, 1e-6)
    p = posts[posts.account_id.isin(set(ids))]
    inside = p[(p.ts >= t0) & (p.ts < t1)].groupby("account_id").size()
    past = p[(p.ts < t0) & (p.ts >= t0 - lookback_days * 86400)].groupby("account_id").size()
    rate_in = inside.reindex(ids, fill_value=0).to_numpy() / win_h
    rate_past = past.reindex(ids, fill_value=0).to_numpy() / (lookback_days * 24)
    return np.log((rate_in + 1e-3) / (rate_past + 1e-3))
