"""Run ECHO end to end on a synthetic scenario and print the verdicts.

    python run_demo.py                       # trains quickly first if models/ is empty
    python run_demo.py --seed 7 --topic "#metroline3"
    python run_demo.py --posts my_posts.csv --accounts my_accounts.csv   # your own data
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import pandas as pd  # noqa: E402

from echo.config import load_config, resolve  # noqa: E402
from echo.pipeline import EchoPipeline  # noqa: E402
from echo.synth.generator import make_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="demo")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--topic", default="#novaphone")
    ap.add_argument("--posts", help="CSV in the unified posts schema (optional)")
    ap.add_argument("--accounts", help="CSV in the unified accounts schema (optional)")
    ap.add_argument("--retrain", action="store_true")
    a = ap.parse_args()

    cfg = load_config()
    models = resolve(cfg["paths"]["models"])
    if a.retrain or not (models / "authenticity.json").exists():
        print("No trained models found: running quick training first (python training/train_all.py --quick)\n")
        import train_all
        train_all.run(quick=True)
        print()

    warnings.simplefilter("ignore")
    pipe = EchoPipeline.load(models, cfg)
    print("Engines:", pipe.modes(), "\n")
    if a.posts:
        posts = pd.read_csv(a.posts)
        accounts = pd.read_csv(a.accounts) if a.accounts else pd.DataFrame({"account_id": posts.account_id.unique()})
        t0 = t1 = None
    else:
        accounts, posts, info = make_dataset(a.preset, seed=a.seed, topic=a.topic)
        t0, t1 = info["t0"], info["t1"]
        print(f"Synthetic dataset '{a.preset}' (seed {a.seed}, topic {a.topic}):")
        for sid, kind in info["scenarios"].items():
            n = posts[posts.scenario_id == sid].account_id.nunique()
            print(f"   {sid:<20} {kind:<16} {n} accounts")
        print()
    report = pipe.run(posts, accounts, t0, t1)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    print("\n" + report.frame().drop(columns=["top signal"]).to_string(index=False))
    for c in report.clusters:
        print(f"\n{c.cluster_id}  {c.verdict}   C = {c.C:.2f}  A = {c.A:.2f}   "
              f"({c.n_accounts} accounts{'' if c.truth is None else ', truth: ' + c.truth})")
        for s in c.signals:
            print("   -", s)
    out = ROOT / "data" / "reports" / "demo_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), indent=2, default=str))
    print(f"\nFull report saved to {out.relative_to(ROOT)}")
    print("Open the interactive app with:  start_echo.bat   (see README, section 4)")


if __name__ == "__main__":
    main()
