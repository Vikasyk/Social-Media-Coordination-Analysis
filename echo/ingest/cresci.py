"""Load the Cresci-2017 dataset into the unified schema.

Download cresci-2017.csv.zip from the Bot Repository (academic use only) and unzip it.
Expected layout (the loader searches recursively, so extra nesting is fine):

    cresci-2017/
      genuine_accounts.csv/users.csv, tweets.csv
      social_spambots_1.csv/users.csv, tweets.csv   (also _2, _3)
      traditional_spambots_1.csv/users.csv ...      (also _2 .. _4)
      fake_followers.csv/users.csv ...

Column names differ slightly between releases. The loader tries several and prints
what it found, so check the first run's output and adjust COLS if needed.

Usage:
    python -m echo.ingest.cresci --root data/raw/cresci-2017 --out data/processed/cresci
"""
import argparse
from pathlib import Path

import pandas as pd

from ..io import save_table
from .schema import validate_accounts, validate_posts

COLS = {
    "account_id": ["id", "user_id"],
    "username": ["screen_name", "name"],
    "created_at": ["created_at", "timestamp"],
    "followers": ["followers_count"],
    "following": ["friends_count"],
    "post_count": ["statuses_count"],
    "bio": ["description"],
}
TWEET_COLS = {
    "post_id": ["id"], "account_id": ["user_id"], "ts": ["timestamp", "created_at"],
    "text": ["text"], "repost_of": ["retweeted_status_id"], "reply_to": ["in_reply_to_status_id"],
}


def _read_csv(path):
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    raise ValueError(f"could not decode {path}")


def _pick(df, names):
    for n in names:
        if n in df.columns:
            return df[n]
    return None


def _group_label(folder: str) -> str:
    return "genuine" if folder.startswith("genuine") else "bot"


def load_group(folder: Path, max_tweets_per_user=200):
    users = _read_csv(folder / "users.csv")
    acc = pd.DataFrame({k: _pick(users, v) for k, v in COLS.items() if _pick(users, v) is not None})
    img = _pick(users, ["default_profile_image"])
    acc["has_avatar"] = ~(pd.to_numeric(img, errors="coerce").fillna(0) > 0) if img is not None else True
    acc["label"] = _group_label(folder.name)
    acc["source"] = "cresci2017:" + folder.name.replace(".csv", "")
    posts = None
    tw = folder / "tweets.csv"
    if tw.exists():
        t = _read_csv(tw)
        posts = pd.DataFrame({k: _pick(t, v) for k, v in TWEET_COLS.items() if _pick(t, v) is not None})
        for c in ("repost_of", "reply_to"):
            if c in posts:
                posts[c] = posts[c].where(pd.to_numeric(posts[c], errors="coerce").fillna(0) > 0)
        posts = validate_posts(posts)
        posts = posts.groupby("account_id", group_keys=False).tail(max_tweets_per_user)
    return validate_accounts(acc), posts


def load_cresci(root):
    root = Path(root)
    folders = sorted({p.parent for p in root.rglob("users.csv")})
    if not folders:
        raise FileNotFoundError(f"no users.csv under {root}")
    accs, posts = [], []
    for f in folders:
        a, p = load_group(f)
        print(f"  {f.name:<32} accounts={len(a):>6}  tweets={0 if p is None else len(p):>8}  label={a.label.iloc[0]}")
        accs.append(a)
        if p is not None:
            posts.append(p)
    acc = pd.concat(accs, ignore_index=True).drop_duplicates("account_id")
    post = pd.concat(posts, ignore_index=True) if posts else None
    return acc, post


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/processed/cresci")
    a = ap.parse_args()
    acc, posts = load_cresci(a.root)
    out = Path(a.out)
    save_table(acc, out / "accounts")
    if posts is not None:
        save_table(posts, out / "posts")
    print(f"saved {len(acc)} accounts" + ("" if posts is None else f", {len(posts)} tweets") + f" -> {out}")
