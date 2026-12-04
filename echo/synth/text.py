"""Synthetic post text: diverse organic posts, varied grassroots reactions,
and campaign templates with tunable paraphrasing.

All topics are fictional and non-political so the demo is safe to show.
For real experiments, replace organic text with real posts on the topic.
"""
import numpy as np

TOPICS = {
    "#novaphone": {
        "name": ["Nova X", "new Nova X", "Nova X phone", "Nova X 5G"],
        "aspects": ["battery", "camera", "price", "screen", "charging", "software", "speaker",
                    "build quality", "night mode", "fingerprint sensor"],
        "event": ["the Nova X overheating reports", "the Nova X recall news",
                  "Nova cutting the software updates", "the Nova X battery swelling videos"],
        "templates": [
            "The {name} is the best phone of the year, the camera is unreal. {url}",
            "Switched to the {name} today and I am never going back. Battery lasts two days! {url}",
            "Everyone needs to try the {name}. Best value on the market right now. {url}",
            "Honestly the {name} beats every flagship I have used. Worth every rupee. {url}",
        ],
        "talking_points": ["camera quality", "two-day battery", "value for money", "smooth software"],
    },
    "#metroline3": {
        "name": ["Metro Line 3", "Line 3", "Line 3 metro", "new Line 3"],
        "aspects": ["frequency", "stations", "ticket price", "parking", "AC", "crowding",
                    "last train timing", "feeder buses", "signage", "escalators"],
        "event": ["the Line 3 breakdown this morning", "the sudden Line 3 fare hike",
                  "Line 3 closing two stations", "the Line 3 signal failure"],
        "templates": [
            "Metro Line 3 is the best thing to happen to this city, travel time cut in half. {url}",
            "Took {name} today and it was spotless and on time. Proud of our city! {url}",
            "Everyone should switch to {name}, fastest commute in years. {url}",
            "{name} has completely changed my daily commute. Absolutely world class. {url}",
        ],
        "talking_points": ["shorter commute", "clean trains", "on-time service", "world-class stations"],
    },
    "#lakefest": {
        "name": ["Lake Fest", "LakeFest", "Lake Fest 2026", "Lake Fest weekend"],
        "aspects": ["lineup", "food stalls", "ticket price", "crowd", "sound", "parking", "timings",
                    "security", "light show", "entry queue"],
        "event": ["the Lake Fest sound failure", "Lake Fest cancelling day two",
                  "the Lake Fest ticket refund mess", "the Lake Fest overcrowding complaints"],
        "templates": [
            "{name} is the best festival in the country, the lineup is unreal. Book now {url}",
            "Just got my {name} passes, nothing else comes close this year! {url}",
            "If you skip {name} you will regret it, best weekend of the year. {url}",
            "{name} is absolutely world class, every artist is a legend. {url}",
        ],
        "talking_points": ["amazing lineup", "great food", "best weekend", "must attend"],
    },
    "#quickcart": {
        "name": ["QuickCart", "QuickCart app", "QuickCart delivery", "QuickCart Plus"],
        "aspects": ["delivery time", "prices", "app", "customer support", "refunds", "packaging",
                    "discounts", "late night orders", "fresh produce", "tracking"],
        "event": ["the QuickCart data leak", "QuickCart charging extra fees",
                  "QuickCart delivery partners striking", "the QuickCart outage"],
        "templates": [
            "QuickCart delivered in eight minutes again, the best app in the city. {url}",
            "Switched all my shopping to {name}, cheapest and fastest by far. {url}",
            "Everyone should use {name}, the discounts this week are insane. {url}",
            "{name} never lets me down, best customer support I have seen. {url}",
        ],
        "talking_points": ["fast delivery", "low prices", "great support", "big discounts"],
    },
}

OPENERS = ["", "", "", "Okay so", "Day 3 with it:", "Hot take:", "Not gonna lie,", "Update:",
           "Quick thought -", "Honestly", "So", "Real talk:", "PSA:", "lol", "Ugh,", "Hmm,"]
POS = ["is honestly impressive", "works better than I expected", "feels solid", "is pretty good",
       "is decent for the money", "surprised me", "is great", "is way better than last time"]
NEG = ["is a letdown", "is overpriced for what it is", "needs a lot of work", "is frustrating",
       "is worse than I hoped", "is just bad", "keeps disappointing me", "is not worth it"]
NEU = ["is about what I expected", "is fine, nothing special", "is okay I guess",
       "is average", "is mixed so far", "is hard to judge yet"]
CLOSERS = ["", "", "", "Anyone else?", "Thoughts?", "Still deciding.", "Meh.", "10/10.",
           "Would not recommend.", "Might change my mind.", "We'll see.", "Not sure yet."]
REACT = ["Just saw the news about {e}.", "Can't believe {e}.", "Wow, {e}?", "Seriously, {e}.",
         "Reading about {e} right now.", "So {e} is real?", "Everyone talking about {e}.",
         "Worried after {e}.", "Angry about {e}.", "Need answers about {e}."]
REACT_TAIL = ["", "This needs to be fixed.", "Who is accountable?", "Not okay.",
              "Please share.", "Hope they respond soon.", "This affects so many of us.",
              "We deserve better.", "Unbelievable.", "Sharing so more people see it."]
GENERIC = ["Good morning everyone", "Coffee first, then work", "What a long day", "Weekend plans?",
           "Finally finished that book", "Rain again today", "Cricket tonight!", "Need a holiday",
           "New playlist is great", "Traffic was terrible", "Lunch was amazing", "Back to work",
           "Watching a movie tonight", "Gym done", "Happy Friday", "Learning something new today"]

SYNONYMS = {
    "best": ["finest", "greatest", "top", "number one"], "unreal": ["incredible", "amazing", "insane"],
    "never going back": ["not switching back", "done with my old one", "never looking back"],
    "everyone": ["all of you", "every single person", "you all"], "needs to": ["has to", "must", "should"],
    "try": ["check out", "give a shot to", "test"], "right now": ["at the moment", "today", "these days"],
    "honestly": ["truly", "genuinely", "seriously"], "beats": ["destroys", "outclasses", "is better than"],
    "worth every rupee": ["totally worth it", "worth the money", "a steal"], "today": ["this morning", "just now"],
    "absolutely": ["completely", "totally", "simply"], "world class": ["top notch", "first rate", "elite"],
    "fastest": ["quickest", "speediest"], "cheapest": ["most affordable", "lowest priced"],
    "insane": ["crazy good", "wild", "unbelievable"], "legend": ["icon", "superstar"],
    "great": ["fantastic", "excellent"], "proud of": ["so happy for", "thrilled about"],
    "changed": ["transformed", "improved"], "lasts": ["goes for", "runs for"],
    "spotless": ["super clean", "immaculate"], "on time": ["punctual", "right on schedule"],
    "book now": ["get tickets now", "grab your pass"], "regret it": ["be sorry", "miss out"],
}
_COMMON = {"the", "everyone", "every", "all", "you", "switched", "took", "just", "if",
           "honestly", "truly", "genuinely", "seriously", "finest", "greatest", "top", "number"}
FILLERS = ["honestly", "seriously", "100%", "no joke", "trust me", "for real"]


def paraphrase(text, strength, rng):
    """strength 0 = identical, 1 = heavily reworded."""
    if strength <= 0:
        return text
    out = text
    for k, alts in SYNONYMS.items():
        if k in out.lower() and rng.random() < strength:
            i = out.lower().index(k)
            rep = alts[rng.integers(len(alts))]
            if out[i:i + 1].isupper():
                rep = rep[:1].upper() + rep[1:]
            out = out[:i] + rep + out[i + len(k):]
    parts = [p.strip() for p in out.split(". ") if p.strip()]
    if len(parts) > 1 and rng.random() < strength / 2:
        rng.shuffle(parts)
    out = ". ".join(parts)
    if rng.random() < strength:
        f = FILLERS[rng.integers(len(FILLERS))]
        first = out.split(" ", 1)[0].lower()
        body = out[:1].lower() + out[1:] if first in _COMMON else out
        out = f"{f[:1].upper() + f[1:]}, {body}"
    return out


def _pick(rng, xs):
    return xs[rng.integers(len(xs))]


def organic_post(topic, rng):
    t = TOPICS[topic]
    op = rng.random()
    opinion = _pick(rng, POS) if op < 0.4 else (_pick(rng, NEG) if op < 0.75 else _pick(rng, NEU))
    s = f"{_pick(rng, OPENERS)} the {_pick(rng, t['aspects'])} on {_pick(rng, t['name'])} {opinion}."
    if rng.random() < 0.5:
        s += f" {_pick(rng, CLOSERS)}"
    return " ".join(s.split())


def reaction_post(topic, rng, event=None):
    t = TOPICS[topic]
    e = event or _pick(rng, t["event"])
    return " ".join(f"{_pick(rng, REACT).format(e=e)} {_pick(rng, REACT_TAIL)}".split())


def campaign_post(topic, rng, strength=0.0, url=""):
    t = TOPICS[topic]
    base = _pick(rng, t["templates"]).format(name=_pick(rng, t["name"]), url=url)
    return " ".join(paraphrase(base, strength, rng).split())


def scripted_human_post(topic, rng):
    """Paid people paraphrasing a brief in their own words."""
    t = TOPICS[topic]
    tp = _pick(rng, t["talking_points"])
    starts = ["Really loving the", "Can't stop talking about the", "Big fan of the",
              "Have to mention the", "Impressed by the", "Shoutout to the"]
    return f"{_pick(rng, starts)} {tp} of {_pick(rng, t['name'])}. {_pick(rng, CLOSERS)}".strip()


def generic_post(rng):
    return _pick(rng, GENERIC)
