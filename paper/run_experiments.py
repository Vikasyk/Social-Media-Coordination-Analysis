"""Generate every figure, table and number used in the ECHO paper.

    python paper/run_experiments.py            # full run (about 15-30 min on a laptop CPU)
    python paper/run_experiments.py --quick    # fewer repetitions, for a test run

Outputs go to paper/generated/:
    figures/*.pdf (vector, for LaTeX) and *.png    tables/*.tex (booktabs tabulars)
    macros.tex (every number quoted in the text)    results.json (everything, machine readable)

The neural engines are trained here from scratch with fixed seeds, so the paper is
reproducible. Without PyTorch the classical baselines stand in, and the macro
\\EnginesMode says so. Each experiment is independent: if one fails, the others still
run and the missing outputs get placeholders.
"""
import argparse
import re
import json
import logging
import math
import sys
import time
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
warnings.simplefilter("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.metrics import (adjusted_rand_score, average_precision_score,  # noqa: E402
                             normalized_mutual_info_score, roc_auc_score, roc_curve)

from echo.config import load_config  # noqa: E402
from echo.engines._torch import HAS_TORCH, torch  # noqa: E402
from echo.engines.authenticity import AuthenticityEngine  # noqa: E402
from echo.engines.content import ContentEngine  # noqa: E402
from echo.engines.temporal import TemporalEngine  # noqa: E402
from echo.features.profile import group_homogeneity, profile_features  # noqa: E402
from echo.features.temporal import activity_matrix, dilate, history_sequences, synchrony  # noqa: E402
from echo.features.text import get_encoder, mean_pairwise_cosine  # noqa: E402
from echo.ingest.schema import validate_accounts, validate_posts  # noqa: E402
from echo.pipeline import EchoPipeline  # noqa: E402
from echo.scoring.fusion import FEATURES as FUSION_FEATURES  # noqa: E402
from echo.scoring.fusion import FusionNeuron, classify, fusion_vector  # noqa: E402
from echo.synth import text as T  # noqa: E402
from echo.synth.generator import T0, account_population, make_dataset  # noqa: E402

OUT = ROOT / "paper" / "generated"
FIG = OUT / "figures"
TAB = OUT / "tables"
MACROS, RESULTS, STATE = {}, {}, {}
CFG = load_config()
DEC = CFG["decision"]
TA, TC, BAND, ALPHA_H = DEC["ta"], DEC["tc"], DEC["review_band"], DEC["alpha"]
ALPHA = 0.025          # per-engine false-positive level used for calibration
QUIET = lambda *a, **k: None  # noqa: E731

# ------------------------------------------------------------------ figure style (IEEE)
COL1, COL2 = 3.45, 7.16
C = {"nn": "#0072B2", "base": "#D55E00", "theory": "#000000", "cib": "#D55E00",
     "grassroots": "#009E73", "paid": "#CC79A7", "organic": "#8C8C8C", "genuine": "#8C8C8C",
     "random_organic": "#8C8C8C", "amber": "#E69F00", "sky": "#56B4E9"}
TRUTH_NAME = {"cib": "Campaign (CIB)", "grassroots": "Grassroots", "paid": "Paid humans",
              "random_organic": "Random organic", "genuine": "Organic cluster"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIX Two Text", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "legend.fontsize": 6.8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 4,
    "axes.grid": True, "grid.linewidth": 0.4, "grid.color": "#e3e3e3", "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42})


from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402


def plain_log(ax, which="y", subs=None):
    axis = ax.yaxis if which == "y" else ax.xaxis
    if subs is not None:
        from matplotlib.ticker import LogLocator
        axis.set_major_locator(LogLocator(base=10, subs=subs))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=220)
    plt.close(fig)


def declare(*names):
    for n in names:
        assert n.isalpha(), n
        MACROS.setdefault(n, "--")


def macro(name, value, fmt="{:.3f}"):
    assert name.isalpha(), name
    MACROS[name] = value if isinstance(value, str) else fmt.format(value)


def table(name, header, rows, align=None):
    align = align or "l" + "r" * (len(header) - 1)
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        lines.append("\\midrule" if r == "MID" else " & ".join(str(x) for x in r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


def f3(x):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"


def pm(m, e, d=3):
    return f"{m:.{d}f} $\\pm$ {e:.{d}f}"


def boot_ci(values, stat=np.mean, B=2000, seed=0):
    v = np.asarray(values, float)
    if len(v) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    bs = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]
    return float(stat(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def conformal_tau(cal_scores, alpha):
    """Split-conformal threshold: the ceil((1-alpha)(m+1))-th smallest calibration score."""
    s = np.sort(np.asarray(cal_scores, float))
    k = int(math.ceil((1 - alpha) * (len(s) + 1)))
    return float("inf") if k > len(s) else float(s[k - 1])


def mode_of(series):
    m = series.dropna().mode()
    return m.iloc[0] if len(m) else None


# ======================================================================================
# E1  Synchrony: null bounds and the jitter law (theory vs simulation)
# ======================================================================================
def J_inf(sigma, delta=30.0, k=1):
    """Closed form of Theorem 2: limiting pairwise synchrony for Gaussian jitter sigma."""
    sigma = np.maximum(np.asarray(sigma, float), 1e-9)
    c, s = (2 * k + 1) * delta, np.sqrt(2) * sigma
    Eo = (2 * c * (norm.cdf(c / s) - 0.5) - 2 * s / np.sqrt(2 * np.pi) * (1 - np.exp(-c ** 2 / (2 * s ** 2)))) / delta
    return Eo / (2 * (2 * k + 1) - Eo)


def simulate_waves(sigma, W, rng, n=40, delta=30, k=1, reps=20):
    out = []
    gap = max(600, 12 * sigma + 4 * delta)        # waves well separated (assumption of Thm 2)
    for _ in range(reps):
        waves = 600 + np.cumsum(np.r_[0, gap + rng.uniform(0, delta, W - 1)]) + rng.uniform(0, delta)
        ts = waves[None, :] + rng.normal(0, sigma, (n, W))
        posts = pd.DataFrame({"account_id": np.repeat(np.arange(n), W).astype(str),
                              "ts": np.floor(ts.ravel()).astype(np.int64)})
        _, A = activity_matrix(posts, 0, int(waves[-1] + gap + 600), delta)
        out.append(synchrony(dilate(A, k)))
    return float(np.mean(out)), float(np.std(out) / np.sqrt(len(out)))


def exp_synchrony_theory(q):
    declare("SyncNullMean", "SyncNullLo", "SyncNullHi", "SyncNullA", "SyncNullB", "SyncTheoryFive",
            "SyncTheoryTwenty", "SyncTheoryPaid", "SyncMaxRelErr", "SyncOrganicMean", "SyncOrganicA",
            "SyncOrganicLo", "SyncOrganicHi", "SyncInvConst", "SyncInvRelErr", "SyncSigmaStar",
            "SyncSigmaStarApprox")
    rng = np.random.default_rng(11)
    # null: uniformly random a-subsets of B bins (Theorem 1)
    B, a, n = 360, 6, 40
    vals = []
    for _ in range(100 if q else 400):
        X = np.zeros((n, B), np.float32)
        for u in range(n):
            X[u, rng.choice(B, a, replace=False)] = 1
        vals.append(synchrony(X))
    macro("SyncNullMean", float(np.mean(vals)), "{:.4f}")
    macro("SyncNullLo", a / (2 * B - a), "{:.4f}")
    macro("SyncNullHi", a / B, "{:.4f}")
    macro("SyncNullA", str(a))
    macro("SyncNullB", str(B))
    # realistic organic accounts from the generator
    acc, posts, info = make_dataset([dict(kind="organic", n=400)], seed=5)
    P = validate_posts(posts)
    win = P[(P.ts >= info["t0"]) & (P.ts < info["t1"])]
    _, A = activity_matrix(win, info["t0"], info["t1"], 30)
    X = dilate(A, 1)
    a_mean = float(X.sum(1).mean())
    org = [synchrony(X[rng.choice(len(X), 40, replace=False)]) for _ in range(100 if q else 300)]
    macro("SyncOrganicMean", float(np.mean(org)), "{:.4f}")
    macro("SyncOrganicA", a_mean, "{:.1f}")
    macro("SyncOrganicLo", a_mean / (2 * X.shape[1] - a_mean), "{:.4f}")
    macro("SyncOrganicHi", a_mean / X.shape[1], "{:.4f}")

    sig = np.array([1, 2, 5, 10, 20, 40, 60, 90, 120, 180, 240, 360, 480], float)
    reps4, reps30 = (8, 3) if q else (25, 8)
    sim4 = [simulate_waves(s, 4, rng, reps=reps4) for s in sig]
    sim30 = [simulate_waves(s, 30, rng, reps=reps30) for s in sig]
    th = J_inf(sig)
    rel = [abs(m - t) / t for (m, _), t in zip(sim30, th)]
    macro("SyncMaxRelErr", 100 * max(rel), "{:.1f}")
    macro("SyncTheoryFive", float(J_inf(5)))
    macro("SyncTheoryTwenty", float(J_inf(20)))
    macro("SyncTheoryPaid", float(J_inf(240)))
    # Corollary 1: J_inf ~ (2k+1) delta / (4 sqrt(pi) sigma); critical jitter where J_inf meets the null bound a/B
    from scipy.optimize import brentq
    k_const = 3 * 30 / (4 * math.sqrt(math.pi))
    macro("SyncInvConst", k_const, "{:.1f}")
    macro("SyncInvRelErr", 100 * abs(k_const / 480 - float(J_inf(480))) / float(J_inf(480)), "{:.1f}")
    hi_org = a_mean / X.shape[1]
    macro("SyncSigmaStar", brentq(lambda v: float(J_inf(v)) - hi_org, 1, 1e6), "{:.0f}")
    macro("SyncSigmaStarApprox", k_const / hi_org, "{:.0f}")
    RESULTS["synchrony_theory"] = {"sigma": sig.tolist(), "theory": th.tolist(),
                                   "sim_W4": sim4, "sim_W30": sim30, "null": vals[:50]}

    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    grid = np.logspace(0, np.log10(600), 200)
    ax.plot(grid, J_inf(grid), color=C["theory"], label=r"Theorem 2: $J_\infty(\sigma)$")
    ax.errorbar(sig, [m for m, _ in sim4], yerr=[1.96 * e for _, e in sim4], fmt="o", ms=3.2,
                color=C["base"], mfc="white", lw=0.8, capsize=1.5, label="Simulation, $W=4$ waves")
    ax.errorbar(sig, [m for m, _ in sim30], yerr=[1.96 * e for _, e in sim30], fmt="s", ms=2.6,
                color=C["nn"], lw=0.8, capsize=1.5, label="Simulation, $W=30$ waves")
    ax.axhspan(a / (2 * B - a), a / B, color=C["organic"], alpha=0.25, lw=0)
    ax.text(1.1, a / (2 * B - a) * 0.62, "independent posting (Thm. 1 bounds)", fontsize=6.3, color="#555555")
    for s, lab in [(5, "fake\naccounts"), (20, "bought\naccounts"), (240, "paid\nhumans")]:
        ax.axvline(s, color="#999999", lw=0.6, ls=":")
        ax.text(s, 1.02, lab, fontsize=5.8, color="#555555", ha="center", va="bottom",
                transform=ax.get_xaxis_transform(), linespacing=0.95)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.0035, 1.3)
    plain_log(ax, "x")
    plain_log(ax, "y")
    ax.set_xlabel(r"timing jitter $\sigma$ (s)")
    ax.set_ylabel(r"group synchrony $S(G)$")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.2), handlelength=1.6)
    save(fig, "fig_sync_theory")

    rows = [[f"{int(s)}", f"{t:.4f}", pm(m4, e4, 4), pm(m30, e30, 4), f"{100 * r:.1f}"]
            for s, t, (m4, e4), (m30, e30), r in zip(sig, th, sim4, sim30, rel)]
    table("tab_sync_theory", [r"$\sigma$ (s)", r"$J_\infty(\sigma)$", "Sim. $W{=}4$", "Sim. $W{=}30$",
                              r"Err. (\%)"], rows)


# ======================================================================================
# E2  Monte-Carlo permutation test on a demo dataset, and its type-I error under H0
# ======================================================================================
def exp_permutation(q):
    declare("PermR", "PermMinP", "PermTypeIErr", "PermTypeIErrTen", "PermHzeroTrials", "PermSeFive", "PermSeTen")
    pipe = STATE["pipe"]
    acc, posts, info = make_dataset("demo", seed=42)
    rep = pipe.run(posts, acc, info["t0"], info["t1"], log=QUIET)
    pool, Amat, _, _ = rep.activity
    X = dilate(Amat, CFG["features"]["tolerance_bins"])
    row = {a: i for i, a in enumerate(pool)}
    rng = np.random.default_rng(3)
    R = 300 if q else 1000
    macro("PermR", str(R))
    macro("PermMinP", 1 / (R + 1), "{:.4f}")
    rows, boxes = [], []
    for c in rep.clusters:
        idx = np.array([row[a] for a in c.accounts])
        obs = synchrony(X[idx])
        null = np.array([synchrony(X[rng.choice(len(pool), len(idx), replace=False)]) for _ in range(R)])
        p = (1 + np.sum(null >= obs)) / (R + 1)
        z = (obs - null.mean()) / max(null.std(), 0.01)
        rows.append([c.cluster_id, TRUTH_NAME.get(c.truth, c.truth), str(len(idx)), f"{obs:.3f}",
                     pm(null.mean(), null.std(), 3), f"{z:.1f}", f"{p:.4f}"])
        boxes.append((c.cluster_id, c.truth, obs, null))
    table("tab_permutation", ["Cluster", "Truth", "$n$", "$S(G)$", "Null mean $\\pm$ sd", "$z$", "$\\hat p$"], rows,
          "llrrrrr")

    # type-I error: draw G itself from the pool (H0 true), compute p-hat with R0 draws
    R0, trials = 199, (150 if q else 500)
    ps = []
    for _ in range(trials):
        g = rng.choice(len(pool), 40, replace=False)
        obs = synchrony(X[g])
        null = [synchrony(X[rng.choice(len(pool), 40, replace=False)]) for _ in range(R0)]
        ps.append((1 + np.sum(np.array(null) >= obs)) / (R0 + 1))
    ps = np.array(ps)
    macro("PermTypeIErr", float(np.mean(ps <= 0.05)))
    macro("PermTypeIErrTen", float(np.mean(ps <= 0.10)))
    macro("PermHzeroTrials", str(trials))
    macro("PermSeFive", math.sqrt(0.05 * 0.95 / trials))
    macro("PermSeTen", math.sqrt(0.10 * 0.90 / trials))
    RESULTS["permutation"] = {"clusters": [r[:4] + r[5:] for r in rows], "typeI_05": float(np.mean(ps <= 0.05))}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL2 * 0.62, 2.1), gridspec_kw={"width_ratios": [1.35, 1]})
    for i, (cid, truth, obs, null) in enumerate(boxes):
        a1.boxplot([null], positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="#eeeeee", lw=0.6), medianprops=dict(color="#555555"),
                   whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
        a1.scatter([i], [obs], color=C.get(truth, "#333333"), s=22, zorder=3, edgecolor="white", lw=0.5)
    a1.set_xticks(range(len(boxes)))
    short = {"cib": "CIB", "grassroots": "grass.", "paid": "paid", "genuine": "org."}
    a1.set_xticklabels([f"{b[0]}\n{short.get(b[1], b[1])}" for b in boxes], fontsize=6.5)
    a1.set_yscale("log")
    plain_log(a1)
    a1.set_ylabel(r"synchrony $S(G)$")
    a1.set_title("(a) observed clusters vs. null groups", loc="left")
    a2.hist(ps, bins=np.linspace(0, 1, 11), color=C["sky"], edgecolor="white", lw=0.5, density=True)
    a2.axhline(1, color="black", lw=0.8, ls="--")
    a2.text(0.5, 1.04, "uniform density", ha="center", va="bottom", fontsize=6.3)
    a2.set_xlabel(r"$\hat p$ under $H_0$")
    a2.set_ylabel("density")
    a2.set_title(r"(b) $\hat p$ under $H_0$", loc="left")
    a2.set_ylim(0, max(1.6, a2.get_ylim()[1]))
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_permutation")


# ======================================================================================
# E3  Engines: ROC/PR, conformal calibration, training curves, content robustness
# ======================================================================================
def content_clusters(topics, n_per_topic, rng):
    texts, spans, y, kind, strength = [], [], [], [], []
    for topic in topics:
        for _ in range(n_per_topic):
            size = int(rng.integers(8, 41))
            r = rng.random()
            if r < 0.5:
                st = float(rng.uniform(0, 1))
                url = f"https://deal{rng.integers(100, 999)}.example/x" if rng.random() < 0.6 else ""
                batch = [T.campaign_post(topic, rng, st, url if rng.random() < 0.7 else "") for _ in range(size)]
                y.append(1), kind.append("campaign"), strength.append(st)
            elif r < 0.75:
                batch = [T.organic_post(topic, rng) for _ in range(size)]
                y.append(0), kind.append("organic"), strength.append(np.nan)
            else:
                ev = T.TOPICS[topic]["event"][rng.integers(4)]
                batch = [T.reaction_post(topic, rng, ev) for _ in range(size)]
                y.append(0), kind.append("reaction"), strength.append(np.nan)
            spans.append((len(texts), len(texts) + size))
            texts += batch
    return texts, spans, np.array(y), np.array(kind), np.array(strength)


def _eval_scores(name, mode, s_cal, s_test, y_test):
    out = {"engine": name, "mode": mode, "auc": float(roc_auc_score(y_test, s_test)),
           "ap": float(average_precision_score(y_test, s_test)), "calib": []}
    for a in [0.01, 0.025, 0.05, 0.1, 0.2]:
        tau = conformal_tau(s_cal, a)
        out["calib"].append({"alpha": a, "fpr": float(np.mean(s_test[~y_test] > tau)),
                             "tpr": float(np.mean(s_test[y_test] > tau))})
    tau = conformal_tau(s_cal, ALPHA)
    out["tau"], out["fpr"], out["tpr"] = tau, float(np.mean(s_test[~y_test] > tau)), float(np.mean(s_test[y_test] > tau))
    out["roc"] = [v.tolist() for v in roc_curve(y_test, s_test)[:2]]
    return out


def calib_resplit(scores, m_cal, alphas, K, seed=0):
    """Theorem 4 holds on average over calibration draws: re-split the genuine pool K times."""
    rng = np.random.default_rng(seed)
    fpr = np.zeros((K, len(alphas)))
    for k in range(K):
        pz = rng.permutation(scores)
        cal, test = pz[:m_cal], pz[m_cal:]
        fpr[k] = [np.mean(test > conformal_tau(cal, a)) for a in alphas]
    return fpr.mean(0), 1.96 * fpr.std(0) / np.sqrt(K)


def exp_engines(q):
    declare("CalibK", "CalibWorstExcess", "EnginesMode", "EncoderName", "AuthAucNN", "AuthAucBase", "AuthApNN", "AuthApBase", "AuthFprNN",
            "AuthTprNN", "AuthFprBase", "AuthTprBase", "TempAucNN", "TempAucBase", "TempFprNN", "TempTprNN",
            "TempFprBase", "TempTprBase", "ContAucNN", "ContAucBase", "ContAccNN", "ContAccBase",
            "NGenuine", "NBots", "NCal", "PermInvDev", "PadInvDev", "ContTestTopic", "AuthEpochs", "TempEpochs")
    macro("EnginesMode", "neural" if HAS_TORCH else "baseline (PyTorch not installed)")
    enc = STATE["encoder"]
    macro("EncoderName", enc.name.replace("_", r"\_"))
    ng, nf, na = (1500, 200, 200) if q else (3000, 400, 400)
    acc, posts = account_population(ng, nf, na, seed=2026)
    A, P = validate_accounts(acc), validate_posts(posts)
    F = profile_features(A, T0).to_numpy()
    bot = (A.label != "genuine").to_numpy()
    rng = np.random.default_rng(7)
    gi = rng.permutation(np.where(~bot)[0])
    m = len(gi)
    fit_i, cal_i, test_g = gi[: int(0.6 * m)], gi[int(0.6 * m): int(0.75 * m)], gi[int(0.75 * m):]
    test_i = np.r_[test_g, np.where(bot)[0]]
    macro("NGenuine", str(int(m)))
    macro("NBots", str(int(bot.sum())))
    macro("NCal", str(len(cal_i)))
    evals, hist = [], {}

    auth = AuthenticityEngine.fit(F[fit_i], epochs=60 if q else 200, verbose=False)
    for mode in (["neural"] if auth.model is not None else []) + ["baseline"]:
        evals.append(_eval_scores("Authenticity", mode, auth.scores(F[cal_i], mode),
                                  auth.scores(F[test_i], mode), bot[test_i]))
    hist["auth"] = auth.meta.get("history", [])
    macro("AuthEpochs", str(len(hist["auth"])) if hist["auth"] else "--")

    X, L, valid = history_sequences(P, A.account_id, T0, CFG["features"]["history_len"], CFG["features"]["min_history"])
    v = valid
    temp = TemporalEngine.fit(X[np.intersect1d(fit_i, np.where(v)[0])], L[np.intersect1d(fit_i, np.where(v)[0])],
                              epochs=10 if q else 40, verbose=False)
    cal_v, test_v = np.intersect1d(cal_i, np.where(v)[0]), np.intersect1d(test_i, np.where(v)[0])
    for mode in (["neural"] if temp.model is not None else []) + ["baseline"]:
        evals.append(_eval_scores("Temporal", mode, temp.scores(X[cal_v], L[cal_v], mode=mode),
                                  temp.scores(X[test_v], L[test_v], mode=mode), bot[test_v]))
    hist["temp"] = temp.meta.get("history", [])
    macro("TempEpochs", str(len(hist["temp"])) if hist["temp"] else "--")

    # calibrate both engines at level ALPHA on the calibration split (Theorem 4), keep for later experiments
    for eng, s_cal_fn in ((auth, lambda md: auth.scores(F[cal_i], md)),
                          (temp, lambda md: temp.scores(X[cal_v], L[cal_v], mode=md))):
        if eng.model is not None:
            eng.tau_nn *= conformal_tau(s_cal_fn("neural"), ALPHA)
        eng.tau_if *= conformal_tau(s_cal_fn("baseline"), ALPHA)
    STATE["auth"], STATE["temp"] = auth, temp

    # content: train on two topics, select the epoch on a third, test on the fourth (never seen)
    topics = list(T.TOPICS)
    ntop = 80 if q else 200
    tr = content_clusters(topics[:2], ntop, rng)
    va = content_clusters(topics[2:3], ntop // 2, rng)
    te = content_clusters(topics[3:], ntop, rng)
    macro("ContTestTopic", topics[3].replace("#", r"\#"))
    E = {k: enc.encode(d[0]) for k, d in (("tr", tr), ("va", va), ("te", te))}
    cl = {k: [E[k][a:b] for a, b in d[1]] for k, d in (("tr", tr), ("va", va), ("te", te))}
    content = ContentEngine.fit(cl["tr"], tr[2], enc.name, epochs=10 if q else 30, verbose=False,
                                val_clusters=cl["va"], val_labels=va[2])
    STATE["content"] = content
    hist["content"] = content.meta.get("history", [])
    mc = {k: np.array([mean_pairwise_cosine(c) for c in cl[k]]) for k in cl}
    ths = np.quantile(mc["va"], np.linspace(0.02, 0.98, 97))
    th = ths[np.argmax([((mc["va"] > t) == va[2]).mean() for t in ths])]
    y_te = te[2].astype(bool)
    cont = {"baseline": {"score": mc["te"], "pred": mc["te"] > th}}
    if content.model is not None:
        prob = np.array([content.analyse(c)["coherence"] for c in cl["te"]])
        cont["neural"] = {"score": prob, "pred": prob > 0.5}
        Et = torch.randn(1, 24, content.d)
        msk = torch.ones(1, 24, dtype=torch.bool)
        with torch.no_grad():
            l0, _ = content.model(Et, msk)
            perm = torch.randperm(24)
            l1, _ = content.model(Et[:, perm], msk[:, perm])
            Ep = torch.cat([Et, torch.zeros(1, 9, content.d)], 1)
            mp = torch.cat([msk, torch.zeros(1, 9, dtype=torch.bool)], 1)
            l2, _ = content.model(Ep, mp)
        macro("PermInvDev", float((l1 - l0).abs().max()), "{:.1e}")
        macro("PadInvDev", float((l2 - l0).abs().max()), "{:.1e}")
    for mode, d in cont.items():
        evals.append({"engine": "Content", "mode": mode, "auc": float(roc_auc_score(y_te, d["score"])),
                      "ap": float(average_precision_score(y_te, d["score"])),
                      "acc": float(np.mean(d["pred"] == y_te)),
                      "fpr": float(np.mean(d["pred"][~y_te])), "tpr": float(np.mean(d["pred"][y_te])),
                      "roc": [v.tolist() for v in roc_curve(y_te, d["score"])[:2]]})

    def get(engine, mode):
        return next((e for e in evals if e["engine"] == engine and e["mode"] == mode), None)
    for eng, key in (("Authenticity", "Auth"), ("Temporal", "Temp"), ("Content", "Cont")):
        for mode, suf in (("neural", "NN"), ("baseline", "Base")):
            e = get(eng, mode)
            if e is None:
                continue
            macro(f"{key}Auc{suf}", e["auc"])
            if key == "Auth":
                macro(f"AuthAp{suf}", e["ap"])
            if key == "Cont":
                macro(f"ContAcc{suf}", e["acc"])
            else:
                macro(f"{key}Fpr{suf}", e["fpr"])
                macro(f"{key}Tpr{suf}", e["tpr"])
    RESULTS["engines"] = [{k: v for k, v in e.items() if k != "roc"} for e in evals]
    RESULTS["training_history"] = hist

    name = {"neural": "neural", "baseline": "baseline"}
    label = {("Authenticity", "neural"): "Profile autoencoder", ("Authenticity", "baseline"): "Isolation Forest",
             ("Temporal", "neural"): "LSTM autoencoder", ("Temporal", "baseline"): "Gap statistics + IF",
             ("Content", "neural"): "Attention pooling", ("Content", "baseline"): "Mean cosine"}
    rows = []
    for e in evals:
        rows.append([e["engine"], label[(e["engine"], e["mode"])], f3(e["auc"]), f3(e["ap"]),
                     f3(e.get("fpr")), f3(e.get("tpr")), f3(e.get("acc"))])
    table("tab_engines", ["Engine", "Model", "ROC-AUC", "AP", "FPR", "TPR", "Acc."], rows, "llrrrrr")

    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.15))
    for ax, eng, ttl in zip(axes, ["Authenticity", "Temporal", "Content"],
                            ["(a) authenticity (profiles)", "(b) temporal (posting rhythm)",
                             f"(c) content (unseen topic {topics[3]})"]):
        for mode in ("neural", "baseline"):
            e = get(eng, mode)
            if e is None:
                continue
            ax.plot(e["roc"][0], e["roc"][1], color=C["nn" if mode == "neural" else "base"],
                    ls="-" if mode == "neural" else "--",
                    label=f"{label[(eng, mode)]} (AUC {e['auc']:.3f})")
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.6, ls=":")
        ax.set_xlabel("false positive rate")
        ax.set_title(ttl, loc="left")
        ax.legend(loc="lower right", fontsize=6, handlelength=1.3, frameon=True, framealpha=1,
                  facecolor="white", edgecolor="none", borderpad=0.3)
    axes[0].set_ylabel("true positive rate")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_roc")

    alphas = [0.01, 0.025, 0.05, 0.1, 0.2]
    K = 20 if q else 50
    pools = {("Authenticity", md): auth.scores(F[np.r_[cal_i, test_g]], md)
             for md in (["neural"] if auth.model is not None else []) + ["baseline"]}
    gv = np.intersect1d(np.r_[cal_i, test_g], np.where(v)[0])
    for md in (["neural"] if temp.model is not None else []) + ["baseline"]:
        pools[("Temporal", md)] = temp.scores(X[gv], L[gv], mode=md)
    calib = {k: calib_resplit(sc, len(cal_i) if k[0] == "Authenticity" else len(cal_v), alphas, K)
             for k, sc in pools.items()}
    RESULTS["calibration_resplit"] = {f"{k[0]}-{k[1]}": {"alpha": alphas, "fpr": m.tolist(), "ci": c.tolist()}
                                      for k, (m, c) in calib.items()}
    macro("CalibK", str(K))
    worst = max(float(np.max(m - np.array(alphas))) for m, _ in calib.values())
    macro("CalibWorstExcess", worst, "{:+.3f}")
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    ax.plot([0, 0.21], [0, 0.21], color="black", lw=0.8, ls="--", label="nominal level ($y=x$)")
    marks = {("Authenticity", "neural"): ("o", C["nn"], "-"), ("Authenticity", "baseline"): ("o", C["base"], "--"),
             ("Temporal", "neural"): ("s", C["nn"], "-"), ("Temporal", "baseline"): ("s", C["base"], "--")}
    for key, (m_, ci) in calib.items():
        mk, col, ls = marks[key]
        ax.errorbar(alphas, m_, yerr=ci, marker=mk, color=col, ls=ls, mfc="white" if key[1] == "baseline" else col,
                    lw=1, capsize=1.5, label=label[key])
    ax.set_xlabel(r"nominal level $\alpha$")
    ax.set_ylabel(f"false-positive rate (mean of {K} splits)")
    ax.legend(loc="upper left")
    save(fig, "fig_calibration")

    fig, axes = plt.subplots(1, 3, figsize=(COL2, 1.85))
    for ax, key, ttl, yl in zip(axes, ["auth", "temp", "content"],
                                ["(a) profile autoencoder", "(b) LSTM autoencoder", "(c) attention pooling"],
                                ["validation MSE", "validation masked MSE", "validation accuracy"]):
        h = hist[key]
        if h:
            ax.plot(np.arange(1, len(h) + 1), h, color=C["nn"])
            if key != "content":
                ax.set_yscale("log")
                plain_log(ax)
        else:
            ax.text(0.5, 0.5, "requires PyTorch\n(run on the laptop)", ha="center", va="center",
                    transform=ax.transAxes, color="#777777")
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_title(ttl, loc="left")
        ax.set_xlabel("epoch")
        ax.set_ylabel(yl)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_training")

    # reconstruction-error / anomaly-score distributions with the calibrated threshold
    mode = "neural" if auth.model is not None else "baseline"
    s = auth.scores(F[test_i], mode)
    yb = bot[test_i]
    fig, ax = plt.subplots(figsize=(COL1, 1.95))
    bins = np.logspace(np.log10(max(s.min(), 1e-3)), np.log10(s.max()), 45)
    ax.hist(s[~yb], bins=bins, color=C["grassroots"], alpha=0.75, label="genuine (held out)")
    ax.hist(s[yb], bins=bins, color=C["cib"], alpha=0.65, label="fake and bought accounts")
    ax.axvline(1.0, color="black", lw=0.9, ls="--", label=rf"calibrated threshold ($\alpha={ALPHA}$)")
    ax.set_xscale("log")
    plain_log(ax, "x", subs=(1.0, 2.0, 5.0))
    ax.set_xlabel("anomaly score / threshold" + (" (autoencoder)" if mode == "neural" else " (Isolation Forest)"))
    ax.set_ylabel("accounts")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.3, columnspacing=0.8)
    save(fig, "fig_recon")

    # content detection vs paraphrase strength on the unseen topic
    st = te[4]
    bins_s = [0, 0.25, 0.5, 0.75, 1.0001]
    fig, ax = plt.subplots(figsize=(COL1, 1.95))
    for mode, d in cont.items():
        rates = []
        for lo, hi in zip(bins_s[:-1], bins_s[1:]):
            sel = y_te & (st >= lo) & (st < hi)
            rates.append(float(np.mean(d["pred"][sel])) if sel.any() else np.nan)
        ax.plot([0.125, 0.375, 0.625, 0.875], rates, marker="o" if mode == "neural" else "s",
                color=C["nn" if mode == "neural" else "base"], ls="-" if mode == "neural" else "--",
                mfc="white" if mode == "baseline" else None, label=label[("Content", mode)])
        RESULTS.setdefault("content_strength", {})[mode] = rates
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("paraphrase strength of campaign text")
    ax.set_ylabel("campaign clusters detected")
    ax.legend(loc="lower left")
    save(fig, "fig_content_strength")


# ======================================================================================
# E4  Fusion neuron: training, convexity certificate, step-size condition
# ======================================================================================
def labelled_groups(pipe, seeds, rng, n_random=6):
    metrics, y, rows = [], [], []
    topics = list(T.TOPICS)
    for i, s in enumerate(seeds):
        topic = topics[i % len(topics)]
        acc, posts, info = make_dataset("demo", seed=s, topic=topic)
        organic = acc[acc.label == "genuine"].account_id.to_numpy()
        randoms = [list(rng.choice(organic, int(rng.integers(10, 80)), replace=False)) for _ in range(n_random)]
        rep = pipe.run(posts, acc, info["t0"], info["t1"], log=QUIET, extra_groups=randoms)
        for c in rep.clusters:
            truth = "random_organic" if c.cluster_id.startswith("R") else c.truth
            metrics.append(c.metrics)
            y.append(int(truth in ("cib", "grassroots", "paid")))
            rows.append((s, topic, c, truth, rep, posts, info))
    return metrics, np.array(y), rows


def exp_fusion(q):
    declare("FusionN", "FusionPos", "FusionAcc", "FusionLemp", "FusionEtaL", "FusionHessMin", "FusionLr",
            "FusionLtwo", "WSync", "WContent", "WTight", "WNet", "WCoh", "FusionBias", "FusionFinalLoss", "FusionMonotoneText", "FusionStepText")
    pipe = EchoPipeline(CFG, STATE["auth"], STATE["temp"], STATE["content"], FusionNeuron(), STATE["encoder"])
    rng = np.random.default_rng(17)
    seeds = (101, 102, 103) if q else (101, 102, 103, 104, 105, 106, 107, 108)
    metrics, y, _ = labelled_groups(pipe, seeds, rng)
    fusion = FusionNeuron().fit(metrics, y)
    pipe.fusion = fusion
    STATE["pipe"] = pipe
    Phi = np.stack([fusion_vector(m) for m in metrics])
    Pt = np.c_[Phi, np.ones(len(Phi))]
    pos = max(y.mean(), 1e-3)
    sw = np.where(y > 0.5, 0.5 / pos, 0.5 / max(1 - pos, 1e-3))
    l2, lr = fusion.meta["l2"], fusion.meta["lr"]
    p = 1 / (1 + np.exp(-(Phi @ fusion.w + fusion.b)))
    reg = np.diag(np.r_[np.full(Phi.shape[1], l2), 0.0])
    H = (Pt.T * (sw * p * (1 - p))) @ Pt / len(y) + reg
    Lemp = float(np.linalg.eigvalsh((Pt.T * sw) @ Pt / (4 * len(y)) + reg).max())
    macro("FusionN", str(len(y)))
    macro("FusionPos", str(int(y.sum())))
    macro("FusionAcc", fusion.meta["train_accuracy"])
    macro("FusionLemp", Lemp)
    macro("FusionEtaL", lr * Lemp)
    macro("FusionHessMin", float(np.linalg.eigvalsh(H).min()), "{:.2e}")
    macro("FusionLr", lr, "{:.2f}")
    macro("FusionLtwo", l2, "{:.0e}")
    macro("FusionBias", fusion.b, "{:.2f}")
    for nm, w in zip(["WSync", "WContent", "WTight", "WNet", "WCoh"], fusion.w):
        macro(nm, float(w), "{:.2f}")
    curve = fusion.meta["loss_history"]
    macro("FusionFinalLoss", curve[-1], "{:.4f}")
    mono = bool(np.all(np.diff(curve) <= 1e-12))
    macro("FusionMonotoneText", "decreased at every recorded step" if mono else "did not decrease at every recorded step")
    macro("FusionStepText", "satisfies" if lr * Lemp <= 1 else "does not satisfy")
    RESULTS["fusion"] = {"w": fusion.w.tolist(), "b": fusion.b, "L_emp": Lemp, "lr": lr,
                         "hessian_min_eig": float(np.linalg.eigvalsh(H).min()), "n": int(len(y))}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL1, 1.75), gridspec_kw={"width_ratios": [1.1, 1]})
    a1.plot(np.arange(len(curve)) * 20, curve, color=C["nn"])
    a1.set_yscale("log")
    plain_log(a1)
    a1.set_xlabel("gradient step")
    a1.set_ylabel("regularised BCE")
    a1.set_title("(a) training loss", loc="left")
    names = [r"$z_{\mathrm{sync}}$", r"$z_{\mathrm{content}}$", r"$\Delta_{\mathrm{tight}}$", r"$z_{\mathrm{net}}$",
             r"$\kappa-\frac{1}{2}$"]
    a2.barh(range(5), fusion.w, color=[C["nn"] if w >= 0 else C["base"] for w in fusion.w], height=0.6)
    a2.set_yticks(range(5))
    a2.set_yticklabels(names)
    a2.invert_yaxis()
    a2.axvline(0, color="black", lw=0.6)
    a2.set_xlabel("weight")
    a2.set_title("(b) learned weights", loc="left")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_fusion")


# ======================================================================================
# E5  System evaluation: metrics with CIs, confusion matrix, decision map, ablations, clustering
# ======================================================================================
EXPECTED = {"cib": "CIB - escalate", "grassroots": "Grassroots movement", "paid": "CIB - escalate",
            "random_organic": "Organic activity", "genuine": "Organic activity"}
VCOLS = ["CIB - escalate", "Grassroots movement", "Needs human review", "Organic activity", "Isolated fakes / spam"]
VSHORT = ["CIB", "Grassroots", "Review", "Organic", "Isol. fakes"]


def exp_system(q):
    declare("SysAcc", "SysAccLo", "SysAccHi", "CibPrec", "CibRec", "CibFone", "CibRecLo", "CibRecHi",
            "GrassFalseCib", "GrassCorrect", "OrgFalseAlarm", "ReviewRate", "ARI", "NMI", "DetEasy", "DetPara",
            "DetAged", "DetPaid", "FoundPaid", "NDatasets", "NGroups", "MacroFone", "AblNoTempCibRec",
            "AblNoContGrass", "AblNoAuthCibRec")
    from evaluate import ABLATIONS, rescore  # project-root evaluate.py
    pipe = STATE["pipe"]
    rng = np.random.default_rng(23)
    nseed = 2 if q else 5
    seeds = [3000 + 10 * i + j for i in range(nseed) for j in range(4)]
    _, _, rows = labelled_groups(pipe, seeds, rng, n_random=5)
    recs, ari, nmi, scen = [], [], [], []
    seen = set()
    for s, topic, c, truth, rep, posts, info in rows:
        recs.append({"seed": s, "truth": truth, "C": c.C, "A": c.A, "verdict": c.verdict, "n": c.n_accounts,
                     **{f"abl_{k}": rescore(c, pipe.fusion, DEC, ab) for k, ab in ABLATIONS.items()}})
        if s in seen:
            continue
        seen.add(s)
        win = posts[(posts.ts >= info["t0"]) & (posts.ts < info["t1"])]
        acc_scen = win.groupby("account_id").scenario_id.agg(mode_of)
        clusters = [x for x in rep.clusters if not x.cluster_id.startswith("R")]
        member = {a: x.cluster_id for x in clusters for a in x.accounts}
        nonorg = acc_scen[~acc_scen.str.startswith("organic")]
        ari.append(adjusted_rand_score(nonorg.values, [member.get(a, f"u_{a}") for a in nonorg.index]))
        nmi.append(normalized_mutual_info_score(nonorg.values, [member.get(a, f"u_{a}") for a in nonorg.index]))
        for sid, kind in info["scenarios"].items():
            if kind == "organic":
                continue
            accs = set(acc_scen[acc_scen == sid].index)
            maj = [x for x in clusters if len(accs & set(x.accounts)) >= 0.5 * len(x.accounts)]
            scen.append({"seed": s, "kind": kind, "found": bool(maj),
                         "cib": any(x.verdict == "CIB - escalate" for x in maj),
                         "grass_ok": bool(maj) and all(x.verdict == "Grassroots movement" for x in maj)})
    df = pd.DataFrame(recs)
    sc = pd.DataFrame(scen)
    macro("NDatasets", str(df.seed.nunique()))
    macro("NGroups", str(len(df)))
    df["correct"] = df.apply(lambda r: r.verdict == EXPECTED[r.truth], axis=1)
    per_seed = df.groupby("seed")

    def seed_stat(fn):
        vals = [fn(g) for _, g in per_seed]
        return boot_ci([v for v in vals if v is not None and np.isfinite(v)])
    acc_ci = seed_stat(lambda g: g.correct.mean())
    rec_ci = seed_stat(lambda g: (g[g.truth == "cib"].verdict == "CIB - escalate").mean() if (g.truth == "cib").any() else np.nan)
    macro("SysAcc", acc_ci[0])
    macro("SysAccLo", acc_ci[1])
    macro("SysAccHi", acc_ci[2])
    macro("CibRecLo", rec_ci[1])
    macro("CibRecHi", rec_ci[2])
    pred_cib = df.verdict == "CIB - escalate"
    true_cib = df.truth == "cib"
    prec = float((pred_cib & true_cib).sum() / max(pred_cib.sum(), 1))
    rec = float((pred_cib & true_cib).sum() / max(true_cib.sum(), 1))
    macro("CibPrec", prec)
    macro("CibRec", rec)
    macro("CibFone", 2 * prec * rec / max(prec + rec, 1e-9))
    g = df[df.truth == "grassroots"]
    macro("GrassFalseCib", float((g.verdict == "CIB - escalate").mean()) if len(g) else float("nan"))
    macro("GrassCorrect", float((g.verdict == "Grassroots movement").mean()) if len(g) else float("nan"))
    o = df[df.truth.isin(["random_organic", "genuine"])]
    macro("OrgFalseAlarm", float(o.verdict.isin(["CIB - escalate", "Grassroots movement"]).mean()))
    macro("ReviewRate", float((df.verdict == "Needs human review").mean()))
    from sklearn.metrics import f1_score
    exp_lab = df.truth.map(EXPECTED)
    macro("MacroFone", float(f1_score(exp_lab, df.verdict, average="macro",
                                      labels=["CIB - escalate", "Grassroots movement", "Organic activity"])))
    macro("ARI", float(np.mean(ari)))
    macro("NMI", float(np.mean(nmi)))
    det = sc.groupby("kind").cib.mean()
    found = sc.groupby("kind").found.mean()
    for kind, nm in (("cib_easy", "DetEasy"), ("cib_paraphrased", "DetPara"), ("cib_aged", "DetAged"),
                     ("paid_humans", "DetPaid")):
        if kind in det:
            macro(nm, float(det[kind]))
    if "paid_humans" in found:
        macro("FoundPaid", float(found["paid_humans"]))

    rows_t = [["Groups correct (accuracy)", f"{acc_ci[0]:.3f} [{acc_ci[1]:.3f}, {acc_ci[2]:.3f}]"],
              ["Macro-F1 (CIB / grassroots / organic)", f3(float(MACROS['MacroFone']))],
              ["CIB precision", f3(prec)], ["CIB recall", f"{rec:.3f} [{rec_ci[1]:.3f}, {rec_ci[2]:.3f}]"],
              ["CIB F1", MACROS["CibFone"]],
              ["Grassroots labelled CIB (false alarm)", MACROS["GrassFalseCib"]],
              ["Grassroots labelled grassroots", MACROS["GrassCorrect"]],
              ["Random organic groups flagged", MACROS["OrgFalseAlarm"]],
              ["Sent to human review", MACROS["ReviewRate"]],
              "MID", ["Adjusted Rand index (clustering)", MACROS["ARI"]],
              ["Normalised mutual information", MACROS["NMI"]]]
    table("tab_system", ["Metric", "Value [95\\% CI]"], rows_t, "lr")

    kinds = [("cib_easy", "Fake accounts, identical text"), ("cib_paraphrased", "Fake accounts, paraphrased"),
             ("cib_aged", "Bought (aged) accounts"), ("paid_humans", "Paid real people"),
             ("grassroots", "Genuine grassroots")]
    rows_s = []
    for k, lab in kinds:
        sub = sc[sc.kind == k]
        if not len(sub):
            continue
        rows_s.append([lab, f3(sub.found.mean()), f3(sub.cib.mean()),
                       f3(sub.grass_ok.mean()) if k == "grassroots" else "--"])
    table("tab_scenarios", ["Scenario", "Found", "Labelled CIB", "Labelled grassroots"], rows_s, "lrrr")

    abl = []
    for k in ABLATIONS:
        col = df[f"abl_{k}"]
        abl.append({"config": k, "acc": float((col == df.truth.map(EXPECTED)).mean()),
                    "cib_rec": float((col[df.truth == "cib"] == "CIB - escalate").mean()),
                    "grass_cib": float((col[df.truth == "grassroots"] == "CIB - escalate").mean()),
                    "grass_ok": float((col[df.truth == "grassroots"] == "Grassroots movement").mean()),
                    "org_fa": float(col[df.truth.isin(["random_organic", "genuine"])].isin(
                        ["CIB - escalate", "Grassroots movement"]).mean()),
                    "review": float((col == "Needs human review").mean())})
    ab = pd.DataFrame(abl).set_index("config")
    macro("AblNoTempCibRec", float(ab.loc["no_temporal", "cib_rec"]))
    macro("AblNoContGrass", float(ab.loc["no_content", "grass_ok"]))
    macro("AblNoAuthCibRec", float(ab.loc["no_authenticity", "cib_rec"]))
    pretty = {"full": "Full ECHO", "no_temporal": "w/o temporal engine", "no_content": "w/o content engine",
              "no_authenticity": "w/o profile autoencoder", "no_network": "w/o network signals",
              "no_homogeneity": "w/o group homogeneity"}
    table("tab_ablation", ["Configuration", "Acc.", "CIB rec.", "Grass.$\\to$CIB", "Grass. ok", "Org. FA", "Review"],
          [[pretty[k], f3(r.acc), f3(r.cib_rec), f3(r.grass_cib), f3(r.grass_ok), f3(r.org_fa), f3(r.review)]
           for k, r in ab.iterrows()], "lrrrrrr")
    RESULTS["system"] = {"groups": df.drop(columns=[c for c in df.columns if c.startswith("abl_")]).to_dict("records"),
                         "ablation": ab.reset_index().to_dict("records"), "scenarios": sc.to_dict("records"),
                         "ari": ari, "nmi": nmi}

    # confusion matrix
    truths = [t for t in ["cib", "paid", "grassroots", "genuine", "random_organic"] if (df.truth == t).any()]
    M = np.array([[((df.truth == t) & (df.verdict == v)).sum() for v in VCOLS] for t in truths])
    fig, ax = plt.subplots(figsize=(COL1, 0.42 * len(truths) + 0.75))
    Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
    ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(truths)):
        for j in range(len(VCOLS)):
            if M[i, j]:
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if Mn[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(VCOLS)))
    ax.set_xticklabels(VSHORT, rotation=0, fontsize=6.5)
    ax.set_yticks(range(len(truths)))
    ax.set_yticklabels([TRUTH_NAME[t] for t in truths], fontsize=6.8)
    ax.set_xlabel("ECHO verdict")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "fig_confusion")

    # decision map of every evaluated group
    fig, ax = plt.subplots(figsize=(COL1, 2.7))
    ax.axvspan(TC - BAND, TC + BAND, color="#000000", alpha=0.06, lw=0)
    ax.fill_between([TC + BAND, 1.05], TA - BAND, TA + BAND, color="#000000", alpha=0.06, lw=0)
    ax.axvline(TC, color="black", lw=0.7, ls="--")
    ax.axhline(TA, color="black", lw=0.7, ls="--")
    jit = np.random.default_rng(0)
    for t in truths:
        d = df[df.truth == t]
        ax.scatter(d.C + jit.normal(0, 0.006, len(d)), d.A + jit.normal(0, 0.006, len(d)),
                   s=8 + 2.2 * np.sqrt(d.n), color=C[t], alpha=0.75, edgecolor="white", lw=0.4,
                   label=TRUTH_NAME[t], marker={"cib": "o", "paid": "D", "grassroots": "^"}.get(t, "s"))
    for x, y, txt in [(0.78, 0.72, "Grassroots"), (0.78, 0.25, "CIB"), (0.22, 0.72, "Organic"),
                      (0.22, 0.25, "Isolated fakes")]:
        ax.text(x, y, txt, ha="center", va="center", fontsize=7, color="#9a9a9a")
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("coordination score $C$")
    ax.set_ylabel("authenticity score $A$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=min(3, len(truths)), fontsize=6.3,
              handletextpad=0.3, columnspacing=0.8)
    save(fig, "fig_decision_map")

    # ablation dot plot
    order = list(ab.index)
    fig, axes = plt.subplots(1, 3, figsize=(COL2 * 0.72, 1.75), sharey=True)
    for ax, col, ttl in zip(axes, ["cib_rec", "grass_ok", "acc"],
                            ["CIB recall", "grassroots correct", "accuracy"]):
        vals = ab.loc[order, col].to_numpy()
        ax.hlines(range(len(order)), 0, vals, color="#cccccc", lw=1.2)
        ax.scatter(vals, range(len(order)), color=[C["nn"] if o == "full" else C["base"] for o in order], s=16, zorder=3)
        ax.set_xlim(-0.03, 1.05)
        ax.set_title(ttl, loc="left")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([pretty[o] for o in order])
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_ablation")


# ======================================================================================
# E6  Robustness sweeps
# ======================================================================================
def run_spec(pipe, spec, seed, topic):
    acc, posts, info = make_dataset(spec, seed=seed, topic=topic)
    rep = pipe.run(posts, acc, info["t0"], info["t1"], log=QUIET)
    win = posts[(posts.ts >= info["t0"]) & (posts.ts < info["t1"])]
    acc_scen = win.groupby("account_id").scenario_id.agg(mode_of)
    out = {}
    for sid, kind in info["scenarios"].items():
        if kind == "organic":
            continue
        accs = set(acc_scen[acc_scen == sid].index)
        maj = [x for x in rep.clusters if len(accs & set(x.accounts)) >= 0.5 * len(x.accounts)]
        out[kind] = {"found": bool(maj), "verdicts": [x.verdict for x in maj]}
    return out


def exp_robustness(q):
    declare("JitterBreak", "DetStrengthOne", "DetAgedOne", "DetSeedHalf", "GrassFprMaxNew", "GrassOkMaxNew",
            "RobustReps")
    pipe = STATE["pipe"]
    reps = 2 if q else 4
    macro("RobustReps", str(reps))
    topics = list(T.TOPICS)
    base = lambda **kw: [dict(kind="organic", n=250), dict(kind="grassroots", n=80, trigger_min=30, decay_min=12,
                                                            new_share=kw.pop("new_share", 0.15)),
                         dict(kind="cib_paraphrased", n=40, launch_min=100, n_waves=4, gap_min=10,
                              jitter_sec=kw.pop("jitter_sec", 5), strength=kw.pop("strength", 0.6),
                              aged_share=kw.pop("aged_share", 0.0), real_seed_share=kw.pop("real_seed_share", 0.0))]
    sweeps = {"jitter_sec": [2, 5, 15, 30, 60, 120, 240, 480], "strength": [0, 0.25, 0.5, 0.75, 1.0],
              "aged_share": [0, 0.25, 0.5, 0.75, 1.0], "real_seed_share": [0, 0.1, 0.2, 0.3, 0.5],
              "new_share": [0, 0.15, 0.3, 0.5, 0.7]}
    if q:
        sweeps["jitter_sec"] = [5, 30, 120, 480]
    res = {}
    for param, values in sweeps.items():
        res[param] = []
        for v in values:
            det = fnd = gfp = gok = 0
            for r in range(reps):
                o = run_spec(pipe, base(**{param: v}), seed=5000 + 97 * r + int(v * 1000) % 89,
                             topic=topics[r % len(topics)])
                camp, gr = o.get("cib_paraphrased", {}), o.get("grassroots", {})
                det += "CIB - escalate" in camp.get("verdicts", [])
                fnd += camp.get("found", False)
                gfp += "CIB - escalate" in gr.get("verdicts", [])
                gok += bool(gr.get("verdicts")) and all(x == "Grassroots movement" for x in gr["verdicts"])
            res[param].append({"value": v, "detected": det / reps, "found": fnd / reps,
                               "grass_cib": gfp / reps, "grass_ok": gok / reps})
    RESULTS["robustness"] = res
    jit = [r for r in res["jitter_sec"] if r["detected"] >= 0.75]
    macro("JitterBreak", str(int(max(r["value"] for r in jit))) if jit else "--")
    macro("DetStrengthOne", res["strength"][-1]["detected"], "{:.2f}")
    macro("DetAgedOne", res["aged_share"][-1]["detected"], "{:.2f}")
    macro("DetSeedHalf", res["real_seed_share"][-1]["detected"], "{:.2f}")
    macro("GrassFprMaxNew", max(r["grass_cib"] for r in res["new_share"]), "{:.2f}")
    macro("GrassOkMaxNew", res["new_share"][-1]["grass_ok"], "{:.2f}")

    titles = {"jitter_sec": (r"(a) timing jitter $\sigma$ (s)", True), "strength": ("(b) paraphrase strength", False),
              "aged_share": ("(c) share of bought accounts", False), "real_seed_share": ("(d) share of real seed accounts", False),
              "new_share": ("(e) new accounts in grassroots", False)}
    fig, grid = plt.subplots(2, 3, figsize=(COL2, 3.1), sharey=True)
    axes = grid.ravel()
    for ax, (param, (ttl, logx)) in zip(axes, titles.items()):
        xs = [r["value"] for r in res[param]]
        if param == "new_share":
            ax.plot(xs, [r["grass_ok"] for r in res[param]], marker="o", color=C["grassroots"], label="labelled grassroots")
            ax.plot(xs, [r["grass_cib"] for r in res[param]], marker="s", color=C["cib"], ls="--", mfc="white",
                    label="labelled CIB (false alarm)")
        else:
            ax.plot(xs, [r["detected"] for r in res[param]], marker="o", color=C["cib"], label="campaign labelled CIB")
            ax.plot(xs, [r["found"] for r in res[param]], marker="s", color=C["organic"], ls="--", mfc="white",
                    label="campaign found by graph")
        if logx:
            ax.set_xscale("log")
            plain_log(ax, "x")
        ax.set_title(ttl, loc="left", fontsize=7.5)
        ax.set_ylim(-0.04, 1.06)
    for ax in (axes[0], axes[3]):
        ax.set_ylabel("rate over runs")
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[4].get_legend_handles_labels()
    axes[5].axis("off")
    axes[5].legend(h1 + h2, ["campaign labelled CIB", "campaign found by the graph",
                             "grassroots labelled grassroots", "grassroots labelled CIB"],
                   loc="center", fontsize=6.8, title=f"{reps} runs per point", title_fontsize=6.8)
    fig.tight_layout(w_pad=0.5, h_pad=1.0)
    save(fig, "fig_robustness")
    rows = []
    for param, nm in [("jitter_sec", "Jitter (s)"), ("strength", "Paraphrase"), ("aged_share", "Bought share"),
                      ("real_seed_share", "Real-seed share")]:
        rows.append([nm, ", ".join(f"{r['value']:g}" for r in res[param]),
                     ", ".join(f"{r['detected']:.2f}" for r in res[param])])
    rows.append(["New-account share", ", ".join(f"{r['value']:g}" for r in res["new_share"]),
                 ", ".join(f"{r['grass_cib']:.2f}" for r in res["new_share"]) + " (false alarm)"])
    table("tab_robustness", ["Sweep", "Values", "Campaign labelled CIB"], rows, "lll")


# ======================================================================================
# E7  Theorem 5 (grassroots false-alarm bound) and detection bound vs. empirical
# ======================================================================================
def exp_bounds(q):
    declare("AlphaBar", "BetaBots", "HZero", "BoundThirty", "BoundThirtyWorst", "EmpFAThirty", "MissBoundThirty",
            "EmpMissThirty", "GenuineFlagRate", "BoundTrials", "FStar")
    auth, temp = STATE["auth"], STATE["temp"]
    ng, nb = (1500, 300) if q else (4000, 600)
    acc, posts = account_population(ng, nb, nb, seed=4040)
    A, P = validate_accounts(acc), validate_posts(posts)
    F = profile_features(A, T0).to_numpy()
    X, L, valid = history_sequences(P, A.account_id, T0, CFG["features"]["history_len"], CFG["features"]["min_history"])
    prof = auth.scores(F)
    rhy = np.where(valid, temp.scores(X, L, CFG["features"]["min_history"]), 0.0)
    flag = (prof > 1) | (rhy > 1)
    bot = (A.label != "genuine").to_numpy()
    created = ((A.created_at - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(days=1)).to_numpy()
    shapes = A.username.str.replace(r"[A-Za-z]+", "a", regex=True).str.replace(r"\d", "9", regex=True)
    digit_heavy = (shapes.str.count("9") >= 4).to_numpy()
    shape_code = pd.factorize(shapes)[0]
    noav = (~A.has_avatar.astype(bool)).to_numpy().astype(float)

    def h_of(idx):
        spread = created[idx].std()
        dh = shape_code[idx][digit_heavy[idx]]
        tmpl = (np.bincount(dh).max() / len(idx)) if len(dh) else 0.0
        return (np.exp(-spread / 30) + tmpl + noav[idx].mean()) / 3

    a_bar = 2 * ALPHA
    macro("AlphaBar", a_bar, "{:.3f}")
    gidx, bidx = np.where(~bot)[0], np.where(bot)[0]
    rng = np.random.default_rng(29)
    half = rng.permutation(bidx)
    beta = float(flag[half[: len(half) // 2]].mean())
    bpool = half[len(half) // 2:]
    macro("BetaBots", beta)
    macro("GenuineFlagRate", float(flag[gidx].mean()))
    f_star = 1 - TA + BAND
    macro("FStar", f_star, "{:.2f}")
    trials = 1500 if q else 5000
    macro("BoundTrials", str(trials))
    sizes = [5, 10, 20, 30, 50, 80]
    out = []
    for n in sizes:
        fa = miss = 0
        hs = []
        for _ in range(trials):
            gsel = rng.choice(gidx, n, replace=False)
            h = h_of(gsel)
            hs.append(h)
            Ag = min(max(1 - flag[gsel].mean() - ALPHA_H * h, 0), 1)
            fa += Ag <= TA - BAND
            bsel = rng.choice(bpool, n, replace=False)
            Ab = min(max(1 - flag[bsel].mean() - ALPHA_H * h_of(bsel), 0), 1)
            miss += Ab > TA - BAND
        h0 = float(np.max(hs))
        bound = lambda h: math.exp(-2 * n * max(0.0, 1 - TA + BAND - ALPHA_H * h - a_bar) ** 2) \
            if 1 - TA + BAND - ALPHA_H * h - a_bar > 0 else 1.0
        mb = math.exp(-2 * n * (beta - f_star) ** 2) if beta > f_star else 1.0
        out.append({"n": n, "emp_fa": fa / trials, "bound_h0": bound(h0), "bound_worst": bound(1.0), "h0": h0,
                    "emp_miss": miss / trials, "bound_miss": mb})
    RESULTS["bounds"] = out
    r30 = next(r for r in out if r["n"] == 30)
    macro("HZero", r30["h0"], "{:.2f}")
    macro("BoundThirty", r30["bound_h0"], "{:.1e}")
    macro("BoundThirtyWorst", r30["bound_worst"], "{:.1e}")
    macro("EmpFAThirty", r30["emp_fa"], "{:.4f}")
    macro("MissBoundThirty", r30["bound_miss"], "{:.1e}")
    macro("EmpMissThirty", r30["emp_miss"], "{:.4f}")

    floor = 1 / trials
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL2 * 0.82, 2.45), sharey=True)
    ns = [r["n"] for r in out]
    a1.plot(ns, [r["bound_worst"] for r in out], color="black", ls=":", label=r"Theorem 5, $h_0=1$")
    a1.plot(ns, [r["bound_h0"] for r in out], color="black", label=r"Theorem 5, observed $h_0$")
    a1.scatter(ns, [max(r["emp_fa"], floor) for r in out], color=C["grassroots"], zorder=3, s=16, marker="v",
               label=f"empirical (0 of {trials}: drawn at 1/{trials})")
    a1.set_yscale("log")
    a1.set_ylim(floor / 3, 1.5)
    a1.set_xlabel("group size $n$")
    a1.set_ylabel("probability")
    a1.set_title("(a) false alarm on a genuine group", loc="left")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6.2)
    a2.plot(ns, [r["bound_miss"] for r in out], color="black", label="Theorem 6 bound")
    a2.scatter(ns, [max(r["emp_miss"], floor) for r in out], color=C["cib"], s=16, zorder=3, marker="v",
               label="empirical (floor as in a)")
    a2.set_xlabel("group size $n$")
    a2.set_title("(b) inauthentic group missed", loc="left")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6.2)
    plain_log(a1)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_bounds")
    table("tab_bounds", ["$n$", "Bound ($h_0{=}1$)", "Bound (obs. $h_0$)", "Empirical FA", "Miss bound", "Empirical miss"],
          [[str(r["n"]), f"{r['bound_worst']:.1e}", f"{r['bound_h0']:.1e}", f"{r['emp_fa']:.4f}",
            f"{r['bound_miss']:.1e}", f"{r['emp_miss']:.4f}"] for r in out])


# ======================================================================================
# E8  Runtime scaling      E9  Numerical checks of the lemmas
# ======================================================================================
def exp_runtime(q):
    declare("RuntimeSlope", "RuntimeLargest", "PostsLargest", "AccountsLargest")
    pipe = STATE["pipe"]
    pipe.encoder.encode(["warm up"])
    sizes = [250, 500, 1000] if q else [250, 500, 1000, 2000, 4000]
    pts = []
    for n in sizes:
        spec = [dict(kind="organic", n=n), dict(kind="grassroots", n=100, trigger_min=30, decay_min=12),
                dict(kind="cib_paraphrased", n=40, launch_min=100, jitter_sec=5, strength=0.6)]
        acc, posts, info = make_dataset(spec, seed=77, topic="#novaphone")
        t = time.time()
        rep = pipe.run(posts, acc, info["t0"], info["t1"], log=QUIET)
        pts.append({"accounts": rep.meta["n_accounts"], "posts": rep.meta["n_posts"], "seconds": time.time() - t})
    RESULTS["runtime"] = pts
    x, y = np.log([p["posts"] for p in pts]), np.log([p["seconds"] for p in pts])
    slope, icpt = np.polyfit(x, y, 1)
    macro("RuntimeSlope", float(slope), "{:.2f}")
    macro("RuntimeLargest", pts[-1]["seconds"], "{:.1f}")
    macro("PostsLargest", f"{pts[-1]['posts']:,}".replace(",", "{,}"))
    macro("AccountsLargest", f"{pts[-1]['accounts']:,}".replace(",", "{,}"))
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    ax.plot([p["posts"] for p in pts], [p["seconds"] for p in pts], "o", color=C["nn"], label="measured")
    xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(np.exp(xx), np.exp(icpt + slope * xx), color="black", lw=0.8, ls="--",
            label=rf"fit: time $\propto$ posts$^{{{slope:.2f}}}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log(ax, "x", subs=(1.0, 2.0, 5.0))
    plain_log(ax, "y", subs=(1.0, 2.0, 5.0))
    ax.set_xlabel("posts in the analysis window")
    ax.set_ylabel("pipeline time (s)")
    ax.legend(loc="upper left")
    save(fig, "fig_runtime")


def exp_lemmas(q):
    declare("CosIdentityErr", "DualGridViolations", "DualGridPairs", "BandFlipsInside", "BandFlipsOutside",
            "BandTrials")
    rng = np.random.default_rng(31)
    errs = []
    for _ in range(200):
        n, d = int(rng.integers(2, 60)), 384
        E = rng.normal(size=(n, d))
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        S = E @ E.T
        errs.append(abs(mean_pairwise_cosine(E.astype(np.float64)) - (S.sum() - n) / (n * (n - 1))))
    macro("CosIdentityErr", float(max(errs)), "{:.1e}")
    dt, N = 60, 200000
    t1 = rng.uniform(0, 1e6, N)
    gap = rng.uniform(0, 2 * dt, N)
    t2 = t1 + gap
    same = lambda off: np.floor((t1 + off) / dt) == np.floor((t2 + off) / dt)
    share = same(0) | same(dt / 2)
    viol = int(np.sum(~share & (gap < dt / 2)) + np.sum(share & (gap >= dt)))
    macro("DualGridViolations", str(viol))
    macro("DualGridPairs", f"{N:,}".replace(",", "{,}"))
    M = 100000
    Cs, As = rng.uniform(0, 1, M), rng.uniform(0, 1, M)
    base = np.array([classify(c, a, TC, TA, BAND) for c, a in zip(Cs, As)])
    hi = np.isin(base, ["CIB - escalate", "Grassroots movement"])

    def flips(scale):
        e = rng.uniform(-scale, scale, (M, 2))
        new = np.array([classify(c + x, a + y, TC, TA, BAND) for c, a, (x, y) in zip(Cs, As, e)])
        bad = (base == "CIB - escalate") & ~np.isin(new, ["CIB - escalate", "Needs human review"])
        bad |= (base == "Grassroots movement") & ~np.isin(new, ["Grassroots movement", "Needs human review"])
        return int(bad[hi].sum())
    macro("BandFlipsInside", str(flips(BAND * 0.999)))
    macro("BandFlipsOutside", str(flips(BAND * 3)))
    macro("BandTrials", f"{M:,}".replace(",", "{,}"))


# ======================================================================================
EXPERIMENTS = [("lemmas", exp_lemmas), ("synchrony_theory", exp_synchrony_theory), ("engines", exp_engines),
               ("fusion", exp_fusion), ("permutation", exp_permutation), ("system", exp_system),
               ("robustness", exp_robustness), ("bounds", exp_bounds), ("runtime", exp_runtime)]
EXPECTED_FIGS = ["fig_sync_theory", "fig_permutation", "fig_roc", "fig_calibration", "fig_training", "fig_recon",
                 "fig_content_strength", "fig_fusion", "fig_confusion", "fig_decision_map", "fig_ablation",
                 "fig_robustness", "fig_bounds", "fig_runtime"]
EXPECTED_TABS = ["tab_sync_theory", "tab_permutation", "tab_engines", "tab_system", "tab_scenarios", "tab_ablation",
                 "tab_robustness", "tab_bounds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer repetitions (for a test run)")
    ap.add_argument("--only", nargs="*", help="run only these experiments (others keep placeholders)")
    a = ap.parse_args()
    for d in (FIG, TAB):
        d.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    STATE["encoder"] = get_encoder(CFG["features"]["encoder"])
    STATE["pipe"] = EchoPipeline(CFG, encoder=STATE["encoder"])
    print(f"ECHO paper experiments ({'quick' if a.quick else 'full'}), PyTorch: {HAS_TORCH}, encoder: {STATE['encoder'].name}")
    status = {}
    if a.only:  # partial rerun: keep the numbers of the experiments that are not rerun
        if (OUT / "macros.tex").exists():
            for line in (OUT / "macros.tex").read_text().splitlines():
                m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", line)
                if m:
                    MACROS[m.group(1)] = m.group(2)
        if (OUT / "results.json").exists():
            old = json.loads((OUT / "results.json").read_text())
            RESULTS.update({k: v for k, v in old.items() if k not in ("status", "macros")})
            status.update(old.get("status", {}))
    for name, fn in EXPERIMENTS:
        if a.only and name not in a.only and name not in ("engines", "fusion"):
            continue
        t = time.time()
        try:
            fn(a.quick)
            status[name] = f"ok ({time.time() - t:.0f} s)"
        except Exception as e:  # keep going; the others are independent
            traceback.print_exc()
            status[name] = f"FAILED: {type(e).__name__}: {e}"
        print(f"  {name:<18} {status[name]}")
    for f in EXPECTED_FIGS:
        if not (FIG / f"{f}.pdf").exists():
            fig, ax = plt.subplots(figsize=(COL1, 1.5))
            ax.text(0.5, 0.5, f"{f}: not generated\n(rerun paper/run_experiments.py)", ha="center", va="center")
            ax.axis("off")
            save(fig, f)
    for t in EXPECTED_TABS:
        if not (TAB / f"{t}.tex").exists():
            (TAB / f"{t}.tex").write_text("\\begin{tabular}{l}\\toprule Not generated: rerun run\\_experiments.py \\\\ \\bottomrule\\end{tabular}\n")
    macro("GeneratedOn", time.strftime("%Y-%m-%d"))
    macro("RunMode", "quick" if a.quick else "full")
    lines = ["% Generated by paper/run_experiments.py. Do not edit: rerun the script instead."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
    (OUT / "macros.tex").write_text("\n".join(lines) + "\n")
    RESULTS["status"] = status
    RESULTS["macros"] = MACROS
    (OUT / "results.json").write_text(json.dumps(RESULTS, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"\nDone in {time.time() - t_all:.0f} s. Outputs in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
