"""Train the Temporal Engine's LSTM autoencoder (+ gap-statistics baseline).

    python training/train_temporal.py                      # synthetic histories
    python training/train_temporal.py --source cresci      # needs data/processed/cresci/posts
"""
import argparse

import _common  # noqa: F401
import numpy as np
from sklearn.metrics import roc_auc_score

from echo.config import load_config, resolve
from echo.engines.temporal import TemporalEngine
from echo.features.temporal import history_sequences
from echo.ingest.schema import validate_accounts, validate_posts
from echo.io import load_table
from echo.synth.generator import T0, account_population


def run(source="synthetic", data_dir="data/processed/cresci", models_dir=None, epochs=40,
        seed=0, use_torch=True, verbose=True):
    cfg = load_config()
    fc = cfg["features"]
    models = resolve(models_dir or cfg["paths"]["models"])
    print(f"== Temporal Engine ({source}) ==")
    if source == "synthetic":
        acc, posts = account_population(3000, 400, 400, seed=seed + 1)
        acc, posts, before = validate_accounts(acc), validate_posts(posts), T0
    else:
        d = resolve(data_dir)
        acc, posts = validate_accounts(load_table(d / "accounts")), validate_posts(load_table(d / "posts"))
        before = int(posts.ts.max()) + 1
    X, L, valid = history_sequences(posts, acc.account_id, before, fc["history_len"], fc["min_history"])
    is_bot = (acc.label.fillna("genuine") != "genuine").to_numpy()
    rng = np.random.default_rng(seed)
    test_genuine = rng.random(len(acc)) < 0.3
    train = valid & ~is_bot & ~test_genuine
    test = valid & (test_genuine | is_bot)
    print(f"  sequences: train genuine={train.sum()}  test genuine={(test & ~is_bot).sum()}  "
          f"test bots={(test & is_bot).sum()}  (skipped short histories: {(~valid).sum()})")
    eng = TemporalEngine.fit(X[train], L[train], epochs=epochs, seed=seed, use_torch=use_torch,
                             verbose=verbose)
    report = {"source": source, "mode": eng.mode}
    for mode in (["neural"] if eng.model is not None else []) + ["baseline"]:
        s, y = eng.scores(X[test], L[test], fc["min_history"], mode=mode), is_bot[test]
        name = "lstm_autoencoder" if mode == "neural" else "gap_stats_iforest"
        report[name] = {"roc_auc": float(roc_auc_score(y, s)) if y.any() else None,
                        "flag_rate_genuine": float((s[~y] > 1).mean()),
                        "flag_rate_bots": float((s[y] > 1).mean()) if y.any() else None}
        print(f"  {name:<18} ROC-AUC {report[name]['roc_auc']:.3f}   flags genuine "
              f"{report[name]['flag_rate_genuine']:.1%}  bots {report[name]['flag_rate_bots']:.1%}")
    eng.save(models)
    _common.write_report(models, "temporal", report)
    return eng, report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "cresci"])
    ap.add_argument("--data", default="data/processed/cresci")
    ap.add_argument("--models", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-torch", action="store_true")
    a = ap.parse_args()
    run(a.source, a.data, a.models, a.epochs, a.seed, not a.no_torch)
