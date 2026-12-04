"""Evaluate ECHO on many synthetic datasets, with engine ablations (experiment E1).

    python evaluate.py                    # 5 seeds x 4 topics, all ablations
    python evaluate.py --seeds 3 --quick

For each scenario it checks what ECHO concluded:
  campaigns (cib)      should be "CIB - escalate"
  grassroots           should NOT be "CIB - escalate" (ideally "Grassroots movement")
  paid humans          known limitation: reported, not expected to be caught
  random organic groups should not be flagged
Results are written to data/reports/evaluation.csv
"""
import argparse
import copy
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from echo.config import load_config, resolve  # noqa: E402
from echo.pipeline import EchoPipeline  # noqa: E402
from echo.scoring.fusion import authenticity_score, classify  # noqa: E402
from echo.synth import text as T  # noqa: E402
from echo.synth.generator import make_dataset  # noqa: E402

ABLATIONS = {
    "full": {},
    "no_temporal": {"z_sync": 0.0, "tight_excess": 0.0, "use_rhythm": False},
    "no_content": {"z_content": 0.0, "coherence": None},
    "no_authenticity": {"use_profile": False},
    "no_network": {"z_net": 0.0},
    "no_homogeneity": {"homogeneity": 0.0},
}


def rescore(c, fusion, dc, ab):
    m = copy.deepcopy(c.metrics)
    for k, v in ab.items():
        if k in m:
            m[k] = v
    use_p, use_r = ab.get("use_profile", True), ab.get("use_rhythm", True)
    if use_p and use_r:
        fa = m["frac_anomalous"]
    elif use_p:
        fa = m["frac_profile_anomalous"]
    elif use_r:
        fa = m["frac_rhythm_anomalous"]
    else:
        fa = 0.0
    C = fusion.predict(m)
    A = authenticity_score(fa, m["homogeneity"], dc["alpha"])
    return classify(C, A, dc["tc"], dc["ta"], dc["review_band"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--start-seed", type=int, default=1000)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    cfg = load_config()
    dc = cfg["decision"]
    pipe = EchoPipeline.load(resolve(cfg["paths"]["models"]), cfg)
    print("Engines:", pipe.modes())
    rows, missed = [], []
    rng = np.random.default_rng(0)
    for i in range(a.seeds):
        for topic in T.TOPICS:
            seed = a.start_seed + i * 10 + list(T.TOPICS).index(topic)
            acc, posts, info = make_dataset("demo", seed=seed, topic=topic)
            organic = acc[acc.label == "genuine"].account_id.to_numpy()
            randoms = [list(rng.choice(organic, int(rng.integers(10, 80)), replace=False)) for _ in range(5)]
            rep = pipe.run(posts, acc, info["t0"], info["t1"], log=lambda *x: None, extra_groups=randoms)
            found = set()
            for c in rep.clusters:
                truth = "random_organic" if c.cluster_id.startswith("R") else c.truth
                found.add(truth)
                row = {"seed": seed, "topic": topic, "group": c.cluster_id, "truth": truth,
                       "n_accounts": c.n_accounts}
                for name, ab in ABLATIONS.items():
                    row[name] = rescore(c, pipe.fusion, dc, ab)
                rows.append(row)
            for sid, kind in info["scenarios"].items():
                if kind == "organic":
                    continue
                accs = set(posts[posts.scenario_id == sid].account_id)
                hit = any(len(accs & set(c.accounts)) >= 0.5 * len(c.accounts)
                          for c in rep.clusters if not c.cluster_id.startswith("R"))
                missed.append({"seed": seed, "scenario": kind, "clustered": hit})
        print(f"  seed block {i + 1}/{a.seeds} done")

    df = pd.DataFrame(rows)
    out = ROOT / "data" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "evaluation.csv", index=False)

    cl = pd.DataFrame(missed).groupby("scenario").clustered.mean()
    print("\nShare of scenarios found as a cluster by the graph step:")
    print(cl.round(2).to_string())
    print("\nOutcome rates per ablation (rows = configuration):")
    summary = []
    for name in ABLATIONS:
        v = df[name]
        t = df.truth
        summary.append({
            "configuration": name,
            "CIB recall": (v[t == "cib"] == "CIB - escalate").mean(),
            "grassroots flagged as CIB": (v[t == "grassroots"] == "CIB - escalate").mean(),
            "grassroots labelled grassroots": (v[t == "grassroots"] == "Grassroots movement").mean(),
            "random organic flagged": v[t == "random_organic"].isin(["CIB - escalate", "Grassroots movement"]).mean(),
            "review rate": (v == "Needs human review").mean(),
        })
    s = pd.DataFrame(summary).set_index("configuration").round(3)
    pd.set_option("display.width", 200)
    print(s.to_string())
    s.to_csv(out / "evaluation_summary.csv")
    print(f"\nSaved {out / 'evaluation.csv'} and evaluation_summary.csv")


if __name__ == "__main__":
    main()
