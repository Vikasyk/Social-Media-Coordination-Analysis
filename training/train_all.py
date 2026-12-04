"""Train every engine in order, on synthetic data by default.

    python training/train_all.py            # full training
    python training/train_all.py --quick    # fewer epochs, for a fast first run
    python training/train_all.py --source cresci   # authenticity + temporal on Cresci-2017
"""
import argparse
import time

import _common  # noqa: F401
import train_authenticity
import train_content
import train_fusion
import train_temporal

from echo.engines._torch import HAS_TORCH


def run(source="synthetic", quick=False, models_dir=None):
    t = time.time()
    if not HAS_TORCH:
        print("!! PyTorch is not installed: engines will train in BASELINE mode only.\n"
              "!! Install it with:  pip install torch   and run this again for the neural engines.\n")
    train_authenticity.run(source, models_dir=models_dir, epochs=60 if quick else 200, verbose=not quick)
    train_temporal.run(source, models_dir=models_dir, epochs=8 if quick else 40, verbose=True)
    train_content.run(models_dir, n_per_topic=80 if quick else 200, epochs=10 if quick else 30)
    train_fusion.run(models_dir, seeds=(101, 102, 103) if quick else (101, 102, 103, 104, 105, 106))
    print(f"\nAll engines trained in {time.time() - t:.0f} s. Models are in the models/ folder.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "cresci"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    run(a.source, a.quick, a.models)
