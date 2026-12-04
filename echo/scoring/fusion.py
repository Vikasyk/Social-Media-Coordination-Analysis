"""Score fusion and the 2x2 decision.

Coordination C = one sigmoid neuron over
    [z_sync, z_content, tight_excess, z_net, coherence - 0.5]
(z-scores clipped to [-5, 10] and divided by 5). It is trained with binary cross-entropy
by gradient descent (training/train_fusion.py). Until then, hand-set defaults are used.

Authenticity A = 1 - frac_anomalous - alpha * homogeneity, clipped to [0, 1].
"""
import json
from pathlib import Path

import numpy as np

FEATURES = ["z_sync", "z_content", "tight_excess", "z_net", "coherence"]
Z_CLIP = (-5.0, 10.0)
DEFAULT_W = [1.0, 0.4, 2.0, 1.2, 1.5]
DEFAULT_B = -1.5


def fusion_vector(m):
    z = lambda v: float(np.clip(v, *Z_CLIP)) / 5.0
    coh = m.get("coherence")
    coh = 0.5 if coh is None else float(coh)
    return np.array([z(m["z_sync"]), z(m["z_content"]), float(m["tight_excess"]),
                     z(m["z_net"]), coh - 0.5], dtype=float)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class FusionNeuron:
    def __init__(self, w=None, b=None, meta=None):
        self.w = np.asarray(DEFAULT_W if w is None else w, float)
        self.b = float(DEFAULT_B if b is None else b)
        self.meta = meta or {"trained": False}

    def predict(self, m):
        return float(_sigmoid(self.w @ fusion_vector(m) + self.b))

    def fit(self, metrics, y, epochs=4000, lr=0.3, l2=1e-3, seed=0):
        """Plain gradient descent on binary cross-entropy (one neuron = logistic unit)."""
        X = np.stack([fusion_vector(m) for m in metrics])
        y = np.asarray(y, float)
        rng = np.random.default_rng(seed)
        w, b = rng.normal(0, 0.1, X.shape[1]), 0.0
        pos = max(y.mean(), 1e-3)
        sw = np.where(y > 0.5, 0.5 / pos, 0.5 / max(1 - pos, 1e-3))   # balance classes
        curve = []
        for it in range(epochs):
            p = _sigmoid(X @ w + b)
            g = (p - y) * sw
            if it % 20 == 0:
                curve.append(float(np.mean(-sw * (y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9)))
                                   + 0.5 * l2 * w @ w))
            w -= lr * (X.T @ g / len(y) + l2 * w)
            b -= lr * g.mean()
        self.w, self.b = w, float(b)
        p = _sigmoid(X @ w + b)
        acc = float(((p > 0.5) == (y > 0.5)).mean())
        loss = float(-np.mean(sw * (y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))))
        self.meta = {"trained": True, "train_accuracy": acc, "train_bce": loss, "n": int(len(y)),
                     "lr": lr, "l2": l2, "loss_history": curve}
        return self

    def save(self, models_dir):
        d = Path(models_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "fusion.json").write_text(json.dumps(
            {"features": FEATURES, "w": self.w.tolist(), "b": self.b, **self.meta}, indent=2))

    @classmethod
    def load(cls, models_dir):
        p = Path(models_dir) / "fusion.json"
        if not p.exists():
            return cls()
        m = json.loads(p.read_text())
        meta = {k: v for k, v in m.items() if k not in ("w", "b", "features")}
        return cls(m["w"], m["b"], meta)


def authenticity_score(frac_anomalous, homogeneity, alpha=0.3):
    return float(np.clip(1.0 - frac_anomalous - alpha * homogeneity, 0.0, 1.0))


VERDICTS = ["CIB - escalate", "Grassroots movement", "Organic activity",
            "Isolated fakes / spam", "Needs human review"]


def classify(C, A, tc=0.5, ta=0.5, band=0.08):
    if C < tc - band:
        return "Organic activity" if A >= ta else "Isolated fakes / spam"
    if abs(C - tc) < band or abs(A - ta) < band:
        return "Needs human review"
    return "Grassroots movement" if A >= ta else "CIB - escalate"
