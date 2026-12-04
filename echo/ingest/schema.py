"""The unified schema every data source is converted into.

accounts: account_id, username, created_at, followers, following, post_count,
          bio, has_avatar, source, label
posts:    post_id, account_id, ts (unix seconds UTC), text, lang, hashtags (list),
          urls (list), repost_of, reply_to, scenario_id
"""
import json
import re

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
HASHTAG_RE = re.compile(r"#\w+", re.UNICODE)
URL_RE = re.compile(r"https?://\S+")


def extract_hashtags(text):
    return [h.lower() for h in HASHTAG_RE.findall(text or "")]


def extract_urls(text):
    return [u.rstrip(".,);!?").rstrip("/").lower() for u in URL_RE.findall(text or "")]


def _as_list(v):
    if isinstance(v, list):
        return v
    if isinstance(v, (tuple, np.ndarray)):
        return list(v)
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("["):
            try:
                return list(json.loads(s))
            except ValueError:
                pass
        return [x for x in re.split(r"[,\s]+", s) if x]
    return []


def _opt_str(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v)
    return s if s and s.lower() not in ("nan", "none") else None


def to_unix_seconds(series: pd.Series) -> pd.Series:
    """Accepts datetimes, ISO strings, or unix s/ms/us numbers."""
    if pd.api.types.is_numeric_dtype(series):
        v = series.to_numpy(dtype="float64")
    else:
        num = pd.to_numeric(series, errors="coerce")
        v = num.to_numpy(dtype="float64", copy=True)
        rest = num.isna() & series.notna()
        if rest.any():
            dt = pd.to_datetime(series[rest].astype(str), utc=True, errors="coerce", format="mixed")
            v[rest.to_numpy()] = ((dt - EPOCH) // pd.Timedelta(seconds=1)).to_numpy(dtype="float64")
    v = np.where(v > 1e14, v / 1e6, np.where(v > 1e11, v / 1e3, v))
    return pd.Series(v, index=series.index)


def validate_accounts(df: pd.DataFrame) -> pd.DataFrame:
    if "account_id" not in df:
        raise ValueError("accounts table needs an 'account_id' column")
    out = pd.DataFrame({"account_id": df["account_id"].astype(str)})
    out["username"] = df.get("username", pd.Series("", index=df.index)).fillna("").astype(str)
    created = pd.to_datetime(df.get("created_at"), utc=True, errors="coerce", format="mixed") \
        if "created_at" in df else pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    if created.notna().any():
        created = created.fillna(created.dropna().median())
    else:
        created = created.fillna(pd.Timestamp("2018-01-01", tz="UTC"))
    out["created_at"] = created
    for col in ("followers", "following", "post_count"):
        s = df[col] if col in df else pd.Series(0, index=df.index)
        out[col] = pd.to_numeric(s, errors="coerce").fillna(0).clip(lower=0).astype("int64")
    out["bio"] = df.get("bio", pd.Series("", index=df.index)).fillna("").astype(str)
    av = df["has_avatar"] if "has_avatar" in df else pd.Series(True, index=df.index)
    out["has_avatar"] = av.fillna(True).astype(bool)
    out["source"] = df.get("source", pd.Series("unknown", index=df.index)).fillna("unknown").astype(str)
    lab = df["label"] if "label" in df else pd.Series(None, index=df.index, dtype=object)
    out["label"] = lab.map(_opt_str).astype(object)
    return out.drop_duplicates("account_id").reset_index(drop=True)


def validate_posts(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("post_id", "account_id", "ts"):
        if c not in df:
            raise ValueError(f"posts table needs a '{c}' column")
    out = pd.DataFrame({"post_id": df["post_id"].astype(str),
                        "account_id": df["account_id"].astype(str),
                        "ts": to_unix_seconds(df["ts"])})
    text = df["text"] if "text" in df else pd.Series("", index=df.index)
    out["text"] = text.fillna("").astype(str)
    lang = df["lang"] if "lang" in df else pd.Series(None, index=df.index, dtype=object)
    out["lang"] = lang.map(_opt_str).astype(object)
    if "hashtags" in df:
        tags = df["hashtags"].map(_as_list)
    else:
        tags = out["text"].map(extract_hashtags)
    out["hashtags"] = tags.map(lambda l: [("#" + str(t).lstrip("#")).lower() for t in l])
    if "urls" in df:
        urls = df["urls"].map(_as_list)
    else:
        urls = out["text"].map(extract_urls)
    out["urls"] = urls.map(lambda l: [str(u).rstrip("/").lower() for u in l])
    for col in ("repost_of", "reply_to", "scenario_id"):
        s = df[col] if col in df else pd.Series(None, index=df.index, dtype=object)
        out[col] = s.map(_opt_str).astype(object)
    out = out.dropna(subset=["ts"])
    out["ts"] = out["ts"].astype("int64")
    return out.drop_duplicates("post_id").sort_values("ts").reset_index(drop=True)
