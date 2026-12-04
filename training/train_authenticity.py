"""Train the Authenticity Engine (profile autoencoder + Isolation Forest baseline).

    python training/train_authenticity.py                      # synthetic accounts
    python training/train_authenticity.py --source cresci      # after running echo.ingest.cresci
"""
import argparse

import _common  # noqa: F401  (sets up import paths)
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from echo.config import load_config, resolve
from echo.engines.authenticity import AuthenticityEngine
from echo.features.profile import profile_features
from echo.ingest.schema import validate_accounts
from echo.io import load_table
from echo.synth.generator import T0, account_population


def load_accounts(source, data_dir, seed):
    if source == "synthetic":
        acc, _ = account_population(3000, 400, 400, seed=seed)
        return validate_accounts(acc), pd.Timestamp(T0, unit="s", tz="UTC")
    acc = validate_accounts(load_table(resolve(data_dir) / "accounts"))
    return acc, acc.created_at.max() + pd.Timedelta(days=30)


def run(source="synthetic", data_dir="data/processed/cresci", models_dir=None, epochs=200,
        seed=0, use_torch=True, verbose=True):
    cfg = load_config()
    models = resolve(models_dir or cfg["paths"]["models"])
    print(f"== Authenticity Engine ({source}) ==")
    acc, now = load_accounts(source, data_dir, seed)
    F = profile_features(acc, now).to_numpy()
    is_bot = (acc.label.fillna("genuine") != "genuine").to_numpy()
    rng = np.random.default_rng(seed)
    test_genuine = rng.random(len(acc)) < 0.3
    train = ~is_bot & ~test_genuine
    test = test_genuine | is_bot
    print(f"  train genuine={train.sum()}  test genuine={(test & ~is_bot).sum()}  test bots={(test & is_bot).sum()}")
    eng = AuthenticityEngine.fit(F[train], epochs=epochs, seed=seed, use_torch=use_torch, verbose=verbose)
    report = {"source": source, "mode": eng.mode}
    for mode in (["neural"] if eng.model is not None else []) + ["baseline"]:
        s, y = eng.scores(F[test], mode=mode), is_bot[test]
        name = "autoencoder" if mode == "neural" else "isolation_forest"
        report[name] = {"roc_auc": float(roc_auc_score(y, s)) if y.any() else None,
                        "flag_rate_genuine": float((s[~y] > 1).mean()),
                        "flag_rate_bots": float((s[y] > 1).mean()) if y.any() else None}
        print(f"  {name:<17} ROC-AUC {report[name]['roc_auc']:.3f}   flags genuine "
              f"{report[name]['flag_rate_genuine']:.1%}  bots {report[name]['flag_rate_bots']:.1%}")
    eng.save(models)
    _common.write_report(models, "authenticity", report)
    return eng, report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "cresci"])
    ap.add_argument("--data", default="data/processed/cresci")
    ap.add_argument("--models", default=None)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-torch", action="store_true")
    a = ap.parse_args()
    run(a.source, a.data, a.models, a.epochs, a.seed, not a.no_torch)
