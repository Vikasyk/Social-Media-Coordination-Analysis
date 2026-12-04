"""Quick end-to-end check of every part of ECHO (about 1-3 minutes).

    python tests/smoke_test.py

If PyTorch is installed it also trains each neural engine for a few epochs, which is the
fastest way to confirm the LSTM, attention and autoencoder code works on your machine.
Uses a temporary models folder, so your trained models are not touched.
"""
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from echo.config import load_config  # noqa: E402
from echo.engines._torch import HAS_TORCH  # noqa: E402

RESULTS = []
STATE = {}


def check(name, needs_torch=False):
    def deco(fn):
        if needs_torch and not HAS_TORCH:
            RESULTS.append((name, "SKIP", "PyTorch not installed"))
            return fn
        t = time.time()
        try:
            note = fn() or ""
            RESULTS.append((name, "PASS", f"{note} ({time.time() - t:.1f} s)"))
        except Exception as e:
            traceback.print_exc()
            RESULTS.append((name, "FAIL", f"{type(e).__name__}: {e}"))
        return fn
    return deco


@check("generator + schema")
def _():
    from echo.ingest.schema import validate_accounts, validate_posts
    from echo.synth.generator import make_dataset
    acc, posts, info = make_dataset("demo", seed=5)
    A, P = validate_accounts(acc), validate_posts(posts)
    assert len(A) > 600 and len(P) > 10000
    STATE["demo"] = (acc, posts, info)
    return f"{len(A)} accounts, {len(P)} posts"


@check("synchrony separates campaign from grassroots")
def _():
    from echo.features.temporal import activity_matrix, dilate, synchrony
    from echo.ingest.schema import validate_posts
    acc, posts, info = STATE["demo"]
    P = validate_posts(posts)
    win = P[(P.ts >= info["t0"]) & (P.ts < info["t1"])]
    rng = np.random.default_rng(0)
    out = {}
    for l, sid in (("cib", "cib_paraphrased_3"), ("grassroots", "grassroots_1")):
        accs = win[win.scenario_id == sid].account_id.unique()
        ids = rng.choice(accs, min(40, len(accs)), replace=False)
        _, A = activity_matrix(win[win.account_id.isin(ids)], info["t0"], info["t1"])
        out[l] = synchrony(dilate(A))
    assert out["cib"] > 3 * out["grassroots"], out
    return f"campaign {out['cib']:.2f} vs grassroots {out['grassroots']:.2f}"


@check("sentence encoder")
def _():
    from echo.features.text import get_encoder
    enc = get_encoder(load_config()["features"]["encoder"])
    E = enc.encode(["The Nova X camera is amazing", "The camera on the Nova X is incredible",
                    "Traffic was terrible this morning"])
    para, unrelated = float(E[0] @ E[1]), float(E[0] @ E[2])
    STATE["encoder"] = enc
    if enc.name != "hashing":
        assert para > unrelated, (para, unrelated)
    return f"{enc.name}: paraphrase sim {para:.2f}, unrelated {unrelated:.2f}"


@check("authenticity engine")
def _():
    from echo.engines.authenticity import AuthenticityEngine
    from echo.features.profile import profile_features
    from echo.ingest.schema import validate_accounts
    from echo.synth.generator import T0, account_population
    acc, posts = account_population(800, 120, 120, seed=3)
    A = validate_accounts(acc)
    F = profile_features(A, T0).to_numpy()
    g = (A.label == "genuine").to_numpy()
    eng = AuthenticityEngine.fit(F[g][:600], epochs=15, verbose=False)
    test = np.ones(len(A), bool)
    test[np.where(g)[0][:600]] = False
    auc = roc_auc_score(~g[test], eng.scores(F[test]))
    assert auc > 0.75, auc
    STATE["pop"] = (acc, posts)
    STATE["auth"] = eng
    return f"mode={eng.mode}, ROC-AUC {auc:.3f}"


@check("temporal engine (LSTM autoencoder)")
def _():
    from echo.engines.temporal import TemporalEngine
    from echo.features.temporal import history_sequences
    from echo.ingest.schema import validate_accounts, validate_posts
    from echo.synth.generator import T0
    acc, posts = STATE["pop"]
    A, P = validate_accounts(acc), validate_posts(posts)
    X, L, v = history_sequences(P, A.account_id, T0)
    g = (A.label == "genuine").to_numpy()
    eng = TemporalEngine.fit(X[g & v][:500], L[g & v][:500], epochs=3, verbose=False)
    s = eng.scores(X[v], L[v])
    auc = roc_auc_score(~g[v], s)
    STATE["temp"] = eng
    return f"mode={eng.mode}, ROC-AUC {auc:.3f}"


@check("content engine (attention pooling)", needs_torch=True)
def _():
    sys.path.insert(0, str(ROOT / "training"))
    from train_content import make_clusters
    from echo.engines.content import ContentEngine
    enc = STATE["encoder"]
    rng = np.random.default_rng(0)
    txt, sp, y = make_clusters(["#novaphone", "#metroline3"], 30, rng)
    E = enc.encode(txt)
    clusters = [E[a:b] for a, b in sp]
    eng = ContentEngine.fit(clusters, y, enc.name, epochs=3, verbose=False)
    out = eng.analyse(clusters[0])
    assert out["coherence"] is not None and 0 <= out["coherence"] <= 1
    STATE["content"] = eng
    return f"val accuracy {eng.meta['val_accuracy']:.2f} after 3 epochs"


@check("full pipeline on a demo scenario")
def _():
    from echo.engines.content import ContentEngine
    from echo.pipeline import EchoPipeline
    from echo.synth.generator import make_dataset
    pipe = EchoPipeline(load_config(), STATE.get("auth"), STATE.get("temp"),
                        STATE.get("content", ContentEngine(None)), encoder=STATE["encoder"])
    with tempfile.TemporaryDirectory() as d:          # save/load round trip
        for e in ("auth", "temp", "content"):
            if e in STATE:
                STATE[e].save(d)
    acc, posts, info = make_dataset("demo", seed=9)
    rep = pipe.run(posts, acc, info["t0"], info["t1"], log=lambda *a: None)
    v = {c.truth: [] for c in rep.clusters}
    for c in rep.clusters:
        v[c.truth].append(c.verdict)
    assert v.get("cib") and all(x == "CIB - escalate" for x in v["cib"]), v
    assert all(x != "CIB - escalate" for x in v.get("grassroots", [])), v
    return f"{len(rep.clusters)} clusters, verdicts by truth: " + \
        "; ".join(f"{k}: {sorted(set(x))}" for k, x in v.items())


print("\nECHO smoke test" + ("" if HAS_TORCH else "  (PyTorch not installed: neural parts skipped)"))
print("-" * 78)
for name, status, note in RESULTS:
    print(f"{status:<5} {name:<45} {note}")
failed = [r for r in RESULTS if r[1] == "FAIL"]
print("-" * 78)
print("ALL GOOD" if not failed else f"{len(failed)} check(s) failed - see the traceback above")
sys.exit(1 if failed else 0)
