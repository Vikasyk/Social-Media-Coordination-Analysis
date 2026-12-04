"""Train the Content Engine's attention pooling network on synthetic clusters.

Positive (1): campaign clusters - a few templates, paraphrased with random strength.
Negative (0): same-topic organic posts, and (hard negatives) varied reactions to one event.
Three topics train the model; the fourth is held out to check it generalises.

    python training/train_content.py
"""
import argparse

import _common  # noqa: F401
import numpy as np

from echo.config import load_config, resolve
from echo.engines.content import ContentEngine
from echo.features.text import get_encoder, mean_pairwise_cosine
from echo.synth import text as T


def make_clusters(topics, n_per_topic, rng):
    texts, spans, labels = [], [], []
    for topic in topics:
        for _ in range(n_per_topic):
            size = int(rng.integers(8, 41))
            y = int(rng.random() < 0.5)
            if y:
                strength = rng.uniform(0.0, 1.0)
                url = f"https://deal{rng.integers(100, 999)}.example/x" if rng.random() < 0.6 else ""
                batch = [T.campaign_post(topic, rng, strength, url if rng.random() < 0.7 else "")
                         for _ in range(size)]
            elif rng.random() < 0.5:
                batch = [T.organic_post(topic, rng) for _ in range(size)]
            else:
                event = T.TOPICS[topic]["event"][rng.integers(4)]
                batch = [T.reaction_post(topic, rng, event) for _ in range(size)]
            spans.append((len(texts), len(texts) + size))
            texts += batch
            labels.append(y)
    return texts, spans, np.array(labels)


def run(models_dir=None, n_per_topic=200, epochs=30, seed=0, verbose=True):
    cfg = load_config()
    models = resolve(models_dir or cfg["paths"]["models"])
    enc = get_encoder(cfg["features"]["encoder"])
    print(f"== Content Engine (encoder: {enc.name}) ==")
    rng = np.random.default_rng(seed)
    topics = list(T.TOPICS)
    train_t, val_t = topics[:-1], topics[-1:]
    tr_txt, tr_sp, tr_y = make_clusters(train_t, n_per_topic, rng)
    va_txt, va_sp, va_y = make_clusters(val_t, n_per_topic, rng)
    print(f"  encoding {len(tr_txt) + len(va_txt)} posts ...")
    E_tr, E_va = enc.encode(tr_txt), enc.encode(va_txt)
    tr_c = [E_tr[a:b] for a, b in tr_sp]
    va_c = [E_va[a:b] for a, b in va_sp]

    # baseline: best threshold on mean cosine, chosen on train, applied to held-out topic
    mc_tr = np.array([mean_pairwise_cosine(c) for c in tr_c])
    mc_va = np.array([mean_pairwise_cosine(c) for c in va_c])
    ths = np.quantile(mc_tr, np.linspace(0.05, 0.95, 91))
    th = ths[np.argmax([((mc_tr > t) == tr_y).mean() for t in ths])]
    base_acc = float(((mc_va > th) == va_y).mean())
    print(f"  baseline (mean cosine > {th:.3f}) held-out topic accuracy: {base_acc:.3f}")

    eng = ContentEngine.fit(tr_c, tr_y, enc.name, epochs=epochs, seed=seed, verbose=verbose,
                            val_clusters=va_c, val_labels=va_y)
    report = {"encoder": enc.name, "mode": eng.mode, "held_out_topic": val_t[0],
              "baseline_mean_cosine_accuracy": base_acc,
              "attention_model_accuracy": eng.meta.get("val_accuracy")}
    if eng.model is not None:
        print(f"  attention model held-out topic accuracy: {report['attention_model_accuracy']:.3f}")
    eng.save(models)
    _common.write_report(models, "content", report)
    return eng, report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None)
    ap.add_argument("--n-per-topic", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(a.models, a.n_per_topic, a.epochs, a.seed)
