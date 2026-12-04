"""Collect live public posts and reposts from Bluesky Jetstream (v2), then
convert them to the unified schema.

Jetstream needs no account or API key. It only carries account DIDs, so
profiles are fetched separately from the public Bluesky API.
The endpoint and event format follow Bluesky's Jetstream v2 docs (Nov 2026):
print a few raw events first, because the format has changed before.

Usage:
    python -m echo.ingest.bluesky_stream collect --keyword "#budget" --limit 20000
    python -m echo.ingest.bluesky_stream convert --raw data/raw/bsky.jsonl --out data/processed/bsky
"""
import argparse
import asyncio
import json
from pathlib import Path

import pandas as pd

from .schema import extract_hashtags, extract_urls, validate_accounts, validate_posts

URL = ("wss://jetstream.us-east.bsky.network/xrpc/network.bsky.jetstream.subscribeEvents"
       "?collections=app.bsky.feed.post&collections=app.bsky.feed.repost&kinds=commit")
PROFILES_API = "https://public.api.bsky.app/xrpc/app.bsky.actor.getProfiles"


async def collect(keyword, out_path, limit=20_000, show_raw=0):
    import websockets
    n = 0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    async with websockets.connect(URL, max_size=2**22) as ws:
        with open(out_path, "a", encoding="utf-8") as f:
            async for raw in ws:
                if show_raw > 0:
                    print(raw[:500]); show_raw -= 1
                ev = json.loads(raw).get("payload", {})
                if ev.get("operation") != "create":
                    continue
                rec = ev.get("record") or {}
                col = ev.get("collection")
                if col == "app.bsky.feed.post" and keyword.lower() not in rec.get("text", "").lower():
                    continue
                f.write(json.dumps({
                    "uri": f"at://{ev['did']}/{col}/{ev.get('rkey')}",
                    "account_id": ev["did"], "time": ev.get("time"), "collection": col,
                    "text": rec.get("text", ""),
                    "repost_of": (rec.get("subject") or {}).get("uri"),
                    "reply_to": ((rec.get("reply") or {}).get("parent") or {}).get("uri"),
                    "lang": (rec.get("langs") or [None])[0],
                }) + "\n")
                n += 1
                if n % 500 == 0:
                    print(f"  {n} events")
                if n >= limit:
                    break
    return n


def to_posts(raw_jsonl):
    rows = [json.loads(l) for l in open(raw_jsonl, encoding="utf-8") if l.strip()]
    df = pd.DataFrame(rows)
    posts = pd.DataFrame({
        "post_id": df["uri"], "account_id": df["account_id"], "ts": df["time"],
        "text": df["text"].fillna(""), "lang": df.get("lang"),
        "repost_of": df.get("repost_of"), "reply_to": df.get("reply_to")})
    posts["hashtags"] = posts["text"].map(extract_hashtags)
    posts["urls"] = posts["text"].map(extract_urls)
    return validate_posts(posts)


def fetch_profiles(dids, batch=25):
    """Look up profiles (followers, bio, creation date) for a list of DIDs.
    Field names follow the Bluesky API docs; check them if lookups come back empty."""
    import httpx
    rows = []
    dids = list(dids)
    with httpx.Client(timeout=20) as client:
        for i in range(0, len(dids), batch):
            r = client.get(PROFILES_API, params=[("actors", d) for d in dids[i:i + batch]])
            if r.status_code != 200:
                print("  profile lookup failed:", r.status_code)
                continue
            for p in r.json().get("profiles", []):
                rows.append({"account_id": p.get("did"), "username": p.get("handle", ""),
                             "created_at": p.get("createdAt"), "followers": p.get("followersCount", 0),
                             "following": p.get("followsCount", 0), "post_count": p.get("postsCount", 0),
                             "bio": p.get("description", ""), "has_avatar": bool(p.get("avatar")),
                             "source": "bluesky"})
    return validate_accounts(pd.DataFrame(rows)) if rows else None


if __name__ == "__main__":
    from ..io import save_table
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--keyword", required=True)
    c.add_argument("--out", default="data/raw/bsky.jsonl")
    c.add_argument("--limit", type=int, default=20000)
    c.add_argument("--show-raw", type=int, default=3)
    v = sub.add_parser("convert")
    v.add_argument("--raw", default="data/raw/bsky.jsonl")
    v.add_argument("--out", default="data/processed/bsky")
    a = ap.parse_args()
    if a.cmd == "collect":
        print("collected", asyncio.run(collect(a.keyword, a.out, a.limit, a.show_raw)), "events")
    else:
        posts = to_posts(a.raw)
        acc = fetch_profiles(posts.account_id.unique())
        save_table(posts, Path(a.out) / "posts")
        if acc is not None:
            save_table(acc, Path(a.out) / "accounts")
        print(f"posts={len(posts)} accounts={0 if acc is None else len(acc)} -> {a.out}")
