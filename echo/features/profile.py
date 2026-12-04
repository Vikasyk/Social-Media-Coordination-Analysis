"""Account profile features (per account) and group homogeneity (per cluster)."""
import re

import numpy as np
import pandas as pd

FEATURES = ["log_age_days", "log_followers", "log_following", "follow_balance",
            "log_posts_per_day", "bio_len", "has_avatar", "name_len", "name_digit_frac",
            "name_entropy"]


def char_entropy(s: str) -> float:
    if not s:
        return 0.0
    p = pd.Series(list(s)).value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum())


def profile_features(acc: pd.DataFrame, now) -> pd.DataFrame:
    """One row per account (index = account_id). Heavy-tailed counts are log-scaled
    so that celebrities do not look like anomalies."""
    now = pd.Timestamp(now, unit="s", tz="UTC") if not isinstance(now, pd.Timestamp) else now
    acc = acc.set_index("account_id")
    f = pd.DataFrame(index=acc.index)
    age = ((now - acc.created_at) // pd.Timedelta(days=1)).clip(lower=1).astype(float)
    name = acc.username.fillna("").astype(str)
    f["log_age_days"] = np.log1p(age)
    f["log_followers"] = np.log1p(acc.followers.astype(float))
    f["log_following"] = np.log1p(acc.following.astype(float))
    f["follow_balance"] = f.log_followers - f.log_following
    f["log_posts_per_day"] = np.log1p(acc.post_count.astype(float) / age)
    f["bio_len"] = acc.bio.fillna("").str.len().clip(upper=300) / 300
    f["has_avatar"] = acc.has_avatar.astype(float)
    f["name_len"] = name.str.len() / 30
    f["name_digit_frac"] = name.str.count(r"\d") / name.str.len().clip(lower=1)
    f["name_entropy"] = name.map(char_entropy) / 5
    return f[FEATURES].astype(np.float32)


def _shape(u: str) -> str:
    return re.sub(r"\d", "9", re.sub(r"[A-Za-z]+", "a", u))


def group_homogeneity(acc: pd.DataFrame) -> dict:
    """Signals a per-account model cannot see: accounts created together, sharing a
    username template, all without avatars. h in [0, 1], high = suspiciously uniform."""
    if acc.empty:
        return {"creation_spread_days": 0.0, "username_template_share": 0.0,
                "no_avatar_share": 0.0, "h": 0.0}
    created = (acc.created_at - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(days=1)
    spread = float(np.std(created.to_numpy(dtype=float)))
    shapes = acc.username.fillna("").map(_shape)
    digit_heavy = shapes[shapes.str.count("9") >= 4]
    template = float(digit_heavy.value_counts().iloc[0] / len(acc)) if len(digit_heavy) else 0.0
    no_avatar = float(1 - acc.has_avatar.astype(float).mean())
    h = float(np.mean([np.exp(-spread / 30), template, no_avatar]))
    return {"creation_spread_days": spread, "username_template_share": template,
            "no_avatar_share": no_avatar, "h": h}
