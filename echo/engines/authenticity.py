"""Authenticity Engine: does an account look like a real, independent person?

Neural:   undercomplete autoencoder (10 -> 32 -> 16 -> 4 -> 16 -> 32 -> 10) trained ONLY on
          genuine accounts. Fake-looking profiles reconstruct badly (high error).
Baseline: Isolation Forest on the same standardised features.

Scores are returned as ratios: error / threshold. A ratio above 1 means "anomalous".
The threshold is a high percentile of the error on held-out genuine accounts.
"""
import copy
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

from ..features.profile import FEATURES
from ._torch import HAS_TORCH, nn, split_indices, torch

if HAS_TORCH:
    class ProfileAutoencoder(nn.Module):
        def __init__(self, d_in, bottleneck=4, dropout=0.1):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(d_in, 32), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(32, 16), nn.ReLU(),
                nn.Linear(16, bottleneck))
            self.decoder = nn.Sequential(
                nn.Linear(bottleneck, 16), nn.ReLU(),
                nn.Linear(16, 32), nn.ReLU(),
                nn.Linear(32, d_in))

        def forward(self, x):
            return self.decoder(self.encoder(x))


class AuthenticityEngine:
    def __init__(self, mean, std, iforest, tau_if, model=None, tau_nn=None, meta=None):
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
        self.iforest, self.tau_if = iforest, float(tau_if)
        self.model, self.tau_nn = model, (None if tau_nn is None else float(tau_nn))
        self.meta = meta or {}

    @property
    def mode(self):
        return "neural" if self.model is not None else "baseline"

    def _standardise(self, F):
        return ((np.asarray(F, np.float32) - self.mean) / self.std).astype(np.float32)

    # ------------------------------------------------------------------ training
    @classmethod
    def fit(cls, F_genuine, epochs=200, lr=1e-3, batch=128, patience=15, val_frac=0.2,
            quantile=0.975, bottleneck=4, seed=0, use_torch=True, verbose=True):
        X = np.asarray(F_genuine, np.float32)
        tr, va = split_indices(len(X), val_frac, seed)
        mean, std = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xtr, Xva = (X[tr] - mean) / std, (X[va] - mean) / std

        iforest = IsolationForest(n_estimators=300, random_state=seed).fit(Xtr)
        tau_if = float(np.quantile(-iforest.score_samples(Xva), quantile))
        meta = {"quantile": quantile, "n_train": int(len(tr)), "bottleneck": bottleneck,
                "features": FEATURES, "d_in": int(X.shape[1])}
        model = tau_nn = None
        if use_torch and HAS_TORCH:
            torch.manual_seed(seed)
            model = ProfileAutoencoder(X.shape[1], bottleneck)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            xt, xv = torch.tensor(Xtr), torch.tensor(Xva)
            best, best_state, bad, hist = float("inf"), None, 0, []
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(len(xt))
                for i in range(0, len(xt), batch):
                    xb = xt[perm[i:i + batch]]
                    loss = ((model(xb) - xb) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    vl = float(((model(xv) - xv) ** 2).mean())
                hist.append(vl)
                if vl < best - 1e-5:
                    best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
                if verbose and ep % 20 == 0:
                    print(f"    epoch {ep:>3}  val reconstruction MSE {vl:.4f}")
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                err = ((model(xv) - xv) ** 2).mean(1).numpy()
            tau_nn = float(np.quantile(err, quantile))
            meta.update({"epochs_run": len(hist), "best_val_mse": best,
                         "history": [round(float(v), 6) for v in hist]})
        return cls(mean, std, iforest, tau_if, model, tau_nn, meta)

    # ------------------------------------------------------------------ inference
    def scores(self, F, mode=None):
        """Anomaly ratio per account (>1 = anomalous)."""
        mode = mode or self.mode
        if len(F) == 0:
            return np.zeros(0, np.float32)
        Xs = self._standardise(F)
        if mode == "neural" and self.model is not None:
            with torch.no_grad():
                xt = torch.tensor(Xs)
                err = ((self.model(xt) - xt) ** 2).mean(1).numpy()
            return err / self.tau_nn
        return -self.iforest.score_samples(Xs) / self.tau_if

    # ------------------------------------------------------------------ persistence
    def save(self, models_dir):
        d = Path(models_dir)
        d.mkdir(parents=True, exist_ok=True)
        meta = dict(self.meta, mean=self.mean.tolist(), std=self.std.tolist(),
                    tau_if=self.tau_if, tau_nn=self.tau_nn)
        (d / "authenticity.json").write_text(json.dumps(meta, indent=2))
        with open(d / "authenticity_iforest.pkl", "wb") as f:
            pickle.dump(self.iforest, f)
        if self.model is not None:
            torch.save(self.model.state_dict(), d / "authenticity.pt")

    @classmethod
    def load(cls, models_dir):
        d = Path(models_dir)
        meta = json.loads((d / "authenticity.json").read_text())
        with open(d / "authenticity_iforest.pkl", "rb") as f:
            iforest = pickle.load(f)
        model = None
        if HAS_TORCH and (d / "authenticity.pt").exists() and meta.get("tau_nn") is not None:
            model = ProfileAutoencoder(meta["d_in"], meta.get("bottleneck", 4))
            model.load_state_dict(torch.load(d / "authenticity.pt", map_location="cpu"))
            model.eval()
        return cls(meta["mean"], meta["std"], iforest, meta["tau_if"], model, meta.get("tau_nn"), meta)
