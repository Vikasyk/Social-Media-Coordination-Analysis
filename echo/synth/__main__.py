"""python -m echo.synth --preset demo --seed 42 --out data/synthetic/demo"""
import argparse

from .generator import PRESETS, make_dataset, save_dataset

ap = argparse.ArgumentParser(description="Generate a synthetic ECHO scenario dataset")
ap.add_argument("--preset", default="demo", choices=sorted(PRESETS))
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--topic", default="#novaphone")
ap.add_argument("--out", default="data/synthetic/demo")
a = ap.parse_args()

acc, posts, info = make_dataset(a.preset, seed=a.seed, topic=a.topic)
out = save_dataset(acc, posts, info, a.out)
print(f"wrote {len(acc)} accounts, {len(posts)} posts -> {out}")
for sid, kind in info["scenarios"].items():
    print(f"  {sid:<22} {kind}")
