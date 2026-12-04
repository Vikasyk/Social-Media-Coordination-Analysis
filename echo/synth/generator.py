"""Synthetic scenarios with exact ground truth.

Scenario kinds
--------------
organic          real-looking accounts posting independently over the window
grassroots       real people reacting to an event: burst + natural decay, reshares of viral posts
cib_easy         new fake accounts, identical template text, waves with a few seconds of jitter
cib_paraphrased  as above but text is paraphrased (tests the Content Engine)
cib_aged         old "bought" accounts, paraphrased text, more jitter (hard case)
paid_humans      real accounts following a script with minutes of jitter (known limitation)

Every account also gets a posting history before the window, so the
Temporal Engine's LSTM has something to read.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import text as T

T0 = int(pd.Timestamp("2026-11-20T06:00:00Z").timestamp())
WINDOW_MIN = 180
DAY = 86400

FIRST = ["aarav", "priya", "rahul", "ananya", "vikram", "sneha", "arjun", "kavya", "rohan", "isha",
         "neha", "karthik", "divya", "sanjay", "meera", "aditya", "pooja", "nikhil", "shreya", "manoj",
         "alex", "sam", "maria", "omar", "lena", "david", "fatima", "chen", "sara", "tom"]
LAST = ["sharma", "rao", "iyer", "nair", "reddy", "patel", "kumar", "singh", "gowda", "das",
        "khan", "fernandes", "menon", "joshi", "shetty", "smith", "garcia", "lee", "ali", "brown"]
BIOS = ["Engineer. Coffee addict.", "Student | music | cricket", "Views my own.", "Bengaluru based.",
        "Dad, runner, reader", "Designer who loves food", "Teacher. Travel. Books.", "Tech + films",
        "Photographer on weekends", "Product person", "Foodie and traveller", "CS undergrad",
        "Doctor in training", "Marketing @ a startup", "Plant parent", "Chai over coffee"]

PRESETS = {
    "demo": [
        dict(kind="organic", n=400),
        dict(kind="grassroots", n=120, trigger_min=30, decay_min=12),
        dict(kind="cib_easy", n=30, launch_min=60, jitter_sec=3, strength=0.0),
        dict(kind="cib_paraphrased", n=40, launch_min=100, jitter_sec=5, strength=0.7),
        dict(kind="cib_aged", n=30, launch_min=135, jitter_sec=20, strength=0.8),
        dict(kind="paid_humans", n=30, launch_min=150, jitter_sec=240, n_waves=3, gap_min=8),
    ],
    "small": [
        dict(kind="organic", n=150),
        dict(kind="grassroots", n=60, trigger_min=40, decay_min=10),
        dict(kind="cib_paraphrased", n=25, launch_min=100, jitter_sec=5, strength=0.6),
    ],
}


class Builder:
    def __init__(self, seed=42, t0=T0, window_min=WINDOW_MIN, topic="#novaphone"):
        self.rng = np.random.default_rng(seed)
        self.t0, self.t1 = int(t0), int(t0 + window_min * 60)
        self.topic = topic
        self.accounts, self.posts = [], []
        self._a = self._p = 0

    # ------------------------------------------------------------ records
    def _new_account(self, username, created_ts, followers, following, post_count, bio,
                     has_avatar, label):
        aid = f"a{self._a:05d}"
        self._a += 1
        self.accounts.append(dict(
            account_id=aid, username=username,
            created_at=pd.Timestamp(int(created_ts), unit="s", tz="UTC"),
            followers=int(followers), following=int(following), post_count=int(post_count),
            bio=bio, has_avatar=bool(has_avatar), source="synthetic", label=label))
        return aid

    def post(self, aid, ts, text="", hashtags=(), urls=(), repost_of=None, scenario_id=None):
        pid = f"p{self._p:07d}"
        self._p += 1
        self.posts.append(dict(post_id=pid, account_id=aid, ts=int(ts), text=text,
                               hashtags=list(hashtags), urls=list(urls), repost_of=repost_of,
                               reply_to=None, scenario_id=scenario_id))
        return pid

    def _pick(self, xs):
        return xs[self.rng.integers(len(xs))]

    # ------------------------------------------------------------ histories
    def history(self, aid, kind, n, created_ts):
        r, ts = self.rng, []
        if kind == "human":                      # irregular, sleeps at night (IST)
            t = self.t0 - r.uniform(0.5, 36) * 3600
            for _ in range(n):
                t -= r.lognormal(np.log(3 * 3600), 1.2)
                local_hour = ((t / 3600) + 5.5) % 24
                if 1 <= local_hour < 7 and r.random() < 0.85:
                    t -= r.uniform(4, 7) * 3600
                if t < created_ts:
                    break
                ts.append(t)
        elif kind == "bot":                      # rigid schedule, any hour
            period = r.uniform(2, 8) * 3600
            t = self.t0 - r.uniform(0.2, 1.0) * period
            for _ in range(n):
                if t < created_ts:
                    break
                ts.append(t)
                t -= period + r.normal(0, 90)
        elif kind == "dormant":                  # old activity, silent for months
            t = self.t0 - r.uniform(60, 400) * DAY
            for _ in range(n):
                t -= r.lognormal(np.log(2 * DAY), 1.0)
                if t < created_ts:
                    break
                ts.append(t)
        for t in ts:
            self.post(aid, t, T.generic_post(r))

    # ------------------------------------------------------------ account types
    def real_account(self, label="genuine", new=False):
        r = self.rng
        f, l = self._pick(FIRST), self._pick(LAST)
        name = [f"{f}{l}", f"{f}_{l}", f"{f}.{l}", f"{f}{r.integers(1, 100)}", f"the{f}",
                f"{f}_{l[:3]}"][r.integers(6)]
        if new:
            created = self.t0 - r.uniform(1, 30) * DAY
            posts = int(r.integers(8, 60))
        else:
            created = r.uniform(pd.Timestamp("2012-01-01").timestamp(),
                                pd.Timestamp("2025-06-01").timestamp())
            posts = int(max(r.lognormal(6.3, 1.3), 30))
        aid = self._new_account(name, created, r.lognormal(5.0, 1.4), r.lognormal(5.2, 0.9), posts,
                                self._pick(BIOS) if r.random() < 0.85 else "", r.random() < 0.92,
                                label)
        self.history(aid, "human", min(posts, 64), created)
        return aid

    def fake_account(self, created_center, spread_days=3, label="cib"):
        r = self.rng
        name = f"{self._pick(FIRST)}{r.integers(10**7, 10**8)}"
        created = min(created_center + r.normal(0, spread_days) * DAY, self.t0 - DAY)
        posts = int(r.integers(3, 40))
        aid = self._new_account(name, created, r.integers(0, 40), r.integers(150, 1500), posts,
                                "" if r.random() < 0.85 else self._pick(BIOS), r.random() < 0.2,
                                label)
        self.history(aid, "bot", posts, created)
        return aid

    def aged_account(self, label="cib"):
        r = self.rng
        name = f"{self._pick(FIRST)}{self._pick(LAST)[:2]}{r.integers(10, 9999)}"
        created = r.uniform(pd.Timestamp("2015-01-01").timestamp(),
                            pd.Timestamp("2019-12-31").timestamp())
        posts = int(r.integers(10, 80))
        aid = self._new_account(name, created, r.integers(20, 300), r.integers(100, 800), posts,
                                "" if r.random() < 0.5 else self._pick(BIOS), r.random() < 0.7,
                                label)
        self.history(aid, "dormant", min(posts, 64), created)
        return aid

    # ------------------------------------------------------------ scenarios
    def organic(self, n, sid):
        r, topic = self.rng, self.topic
        ids = [self.real_account("genuine") for _ in range(n)]
        originals = []
        for aid in ids:
            for _ in range(r.integers(1, 4)):
                urls = [f"https://news{r.integers(1, 400)}.example/story{r.integers(10**6)}"] \
                    if r.random() < 0.08 else []
                tags = [topic] if r.random() < 0.8 else []
                originals.append((aid, self.post(aid, r.uniform(self.t0, self.t1),
                                                 T.organic_post(topic, r), tags, urls,
                                                 scenario_id=sid)))
        by_id = {p["post_id"]: p["ts"] for p in self.posts[-len(originals):]}
        for aid in ids:
            if r.random() < 0.12:
                owner, pid = originals[r.integers(len(originals))]
                if owner != aid and by_id[pid] < self.t1 - 60:
                    self.post(aid, r.uniform(by_id[pid] + 30, self.t1), "", repost_of=pid,
                              scenario_id=sid)
        return ids

    def grassroots(self, n, sid, trigger_min=60, decay_min=15, new_share=0.15, n_viral=5):
        r, topic = self.rng, self.topic
        event = self._pick(T.TOPICS[topic]["event"])
        trig = self.t0 + trigger_min * 60
        seeds = [self.real_account("genuine") for _ in range(n_viral)]
        viral = [self.post(s, trig + r.uniform(0, 180), T.reaction_post(topic, r, event), [topic],
                           scenario_id=sid) for s in seeds]
        ids = [self.real_account("grassroots", new=r.random() < new_share) for _ in range(n)]
        for aid in ids:
            t = trig + 200 + r.exponential(decay_min * 60)
            t = min(t, self.t1 - r.uniform(60, 900))
            self.post(aid, t, T.reaction_post(topic, r, event), [topic], scenario_id=sid)
            for v in r.choice(viral, size=int(r.integers(2, 4)), replace=False):
                self.post(aid, min(t + r.exponential(300), self.t1 - 1), "", repost_of=str(v),
                          scenario_id=sid)
        return seeds + ids

    def campaign(self, n, sid, kind="cib_paraphrased", launch_min=90, n_waves=4, gap_min=10,
                 jitter_sec=5, strength=0.6, real_seed_share=0.0, aged_share=0.0,
                 extra_tag="#switchnow"):
        r, topic = self.rng, self.topic
        center = self.t0 - r.uniform(5, 15) * DAY
        accs = []
        for _ in range(n):
            if kind == "paid_humans":
                accs.append(self.real_account("paid"))
            elif r.random() < real_seed_share:
                accs.append(self.real_account("cib"))
            elif kind == "cib_aged" or (aged_share > 0 and r.random() < aged_share):
                accs.append(self.aged_account("cib"))
            else:
                accs.append(self.fake_account(center, label="cib"))
        hubs, crowd = accs[:2], accs[2:]
        url = f"https://deal{r.integers(100, 999)}.example/{topic.strip('#')}"
        for w in range(n_waves):
            wt = self.t0 + (launch_min + w * gap_min) * 60
            hub_posts = []
            for h in hubs:
                if kind == "paid_humans":
                    hub_posts.append(self.post(h, wt - 60, T.scripted_human_post(topic, r), [topic],
                                               scenario_id=sid))
                else:
                    hub_posts.append(self.post(h, wt - 30 + r.normal(0, jitter_sec),
                                               T.campaign_post(topic, r, strength, url),
                                               [topic, extra_tag], [url], scenario_id=sid))
            for aid in crowd:
                ts = min(wt + r.normal(0, jitter_sec), self.t1 - 1)
                if r.random() < (0.25 if kind == "paid_humans" else 0.35):
                    self.post(aid, ts, "", repost_of=self._pick(hub_posts), scenario_id=sid)
                elif kind == "paid_humans":
                    self.post(aid, ts, T.scripted_human_post(topic, r), [topic], scenario_id=sid)
                else:
                    use_url = r.random() < 0.7
                    self.post(aid, ts, T.campaign_post(topic, r, strength, url if use_url else ""),
                              [topic, extra_tag], [url] if use_url else [], scenario_id=sid)
        return accs

    # ------------------------------------------------------------ output
    def frames(self):
        acc = pd.DataFrame(self.accounts)
        posts = pd.DataFrame(self.posts).sort_values("ts").reset_index(drop=True)
        return acc, posts


def make_dataset(spec="demo", seed=42, topic="#novaphone", t0=T0, window_min=WINDOW_MIN):
    """Returns (accounts, posts, info). spec is a preset name or a list of dicts."""
    spec = PRESETS[spec] if isinstance(spec, str) else spec
    b = Builder(seed=seed, t0=t0, window_min=window_min, topic=topic)
    scenarios = {}
    for i, s in enumerate(spec):
        s = dict(s)
        kind, n = s.pop("kind"), s.pop("n")
        sid = f"{kind}_{i}"
        scenarios[sid] = kind
        if kind == "organic":
            b.organic(n, sid)
        elif kind == "grassroots":
            b.grassroots(n, sid, **s)
        else:
            b.campaign(n, sid, kind=kind, **s)
    acc, posts = b.frames()
    info = {"t0": b.t0, "t1": b.t1, "topic": topic, "seed": seed, "scenarios": scenarios}
    return acc, posts, info


def account_population(n_genuine=2000, n_fake=300, n_aged=300, seed=0):
    """Accounts plus histories for training the authenticity and temporal engines.
    Labels: genuine | bot."""
    b = Builder(seed=seed)
    for _ in range(n_genuine):
        b.real_account("genuine", new=b.rng.random() < 0.1)
    for _ in range(n_fake):
        b.fake_account(b.t0 - b.rng.uniform(5, 200) * DAY, spread_days=10, label="bot")
    for _ in range(n_aged):
        b.aged_account(label="bot")
    return b.frames()


def save_dataset(acc, posts, info, out_dir):
    from ..io import save_table
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_table(acc, out / "accounts")
    save_table(posts, out / "posts")
    (out / "info.json").write_text(json.dumps(info, indent=2))
    return out


def load_dataset(out_dir):
    from ..io import load_table
    out = Path(out_dir)
    info = json.loads((out / "info.json").read_text())
    return load_table(out / "accounts"), load_table(out / "posts"), info
