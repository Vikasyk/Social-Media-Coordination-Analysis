"""Train the fusion neuron that turns coordination statistics into C.

Runs the pipeline (with the trained engines) on several synthetic datasets.
Label 1 = graph clusters that really are coordinated (campaigns or grassroots),
label 0 = random groups of independent organic accounts.

    python training/train_fusion.py
"""
import argparse

import _common  # noqa: F401
import numpy as np

from echo.config import load_config, resolve
from echo.pipeline import EchoPipeline
from echo.scoring.fusion import FusionNeuron
from echo.synth import text as T
from echo.synth.generator import make_dataset

COORDINATED = {"cib", "grassroots", "paid"}


def run(models_dir=None, seeds=(101, 102, 103, 104, 105, 106), seed=0):
    cfg = load_config()
    models = resolve(models_dir or cfg["paths"]["models"])
    pipe = EchoPipeline.load(models, cfg)
    print("== Fusion neuron ==  engines:", pipe.modes())
    rng = np.random.default_rng(seed)
    topics = list(T.TOPICS)
    metrics, y = [], []
    for i, s in enumerate(seeds):
        acc, posts, info = make_dataset("demo", seed=s, topic=topics[i % len(topics)])
        organic = acc[acc.label == "genuine"].account_id.to_numpy()
        randoms = [list(rng.choice(organic, int(rng.integers(10, 80)), replace=False)) for _ in range(6)]
        rep = pipe.run(posts, acc, info["t0"], info["t1"], log=lambda *a: None, extra_groups=randoms)
        for c in rep.clusters:
            label = 0 if c.cluster_id.startswith("R") else int(c.truth in COORDINATED)
            metrics.append(c.metrics)
            y.append(label)
        print(f"  dataset {s} ({topics[i % len(topics)]}): {len(rep.clusters)} groups")
    fusion = FusionNeuron().fit(metrics, y)
    print(f"  trained on {len(y)} groups ({sum(y)} coordinated): accuracy {fusion.meta['train_accuracy']:.3f}")
    print("  weights:", {k: round(float(v), 3) for k, v in
                         zip(["z_sync", "z_content", "tight_excess", "z_net", "coherence"], fusion.w)},
          "bias", round(fusion.b, 3))
    fusion.save(models)
    _common.write_report(models, "fusion", {**fusion.meta, "w": fusion.w.tolist(), "b": fusion.b})
    return fusion


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    run(a.models)
