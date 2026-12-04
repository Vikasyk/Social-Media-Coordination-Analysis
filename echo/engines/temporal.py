"""Temporal Engine, part 2: each account's own posting rhythm.

(Part 1, synchrony between accounts on a shared clock, lives in features/temporal.py
and scoring/baseline.py because it compares accounts with each other, not with a model.)

Neural:   LSTM sequence autoencoder over the last 64 gaps (log gap, sin/cos hour),
          trained ONLY on genuine accounts with masked MSE and backprop through time.
Baseline: Isolation Forest on simple gap statistics.

Scores are ratios error / threshold (>1 = rhythm unlike a genuine human).
Accounts with too little history get 0 (unknown, not flagged).
"""
import copy
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

from ..features.temporal import gap_statistics
from ._torch import HAS_TORCH, nn, split_indices, torch

if HAS_TORCH:
    class LSTMAutoencoder(nn.Module):
        """x: (batch, T, 3) right-padded, lengths: (batch,) -> reconstruction, latent z."""

        def __init__(self, n_feat=3, hidden=64, latent=32, layers=2, dropout=0.2):
            super().__init__()
            self.encoder = nn.LSTM(n_feat, hidden, layers, batch_first=True, dropout=dropout)
            self.to_latent = nn.Linear(hidden, latent)
            self.from_latent = nn.Linear(latent, hidden)
            self.decoder = nn.LSTM(hidden, hidden, layers, batch_first=True, dropout=dropout)
            self.out = nn.Linear(hidden, n_feat)

        def forward(self, x, lengths):
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                       enforce_sorted=False)
            _, (h, _) = self.encoder(packed)          # h: (layers, batch, hidden)
            z = self.to_latent(h[-1])                 # top layer's final hidden state
            dec_in = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
            y, _ = self.decoder(dec_in)
            return self.out(y), z

    def masked_mse(recon, x, lengths):
        """Per-sequence MSE over real (unpadded) steps only."""
        T = x.size(1)
        mask = (torch.arange(T)[None, :] < lengths[:, None]).float()
        err = ((recon - x) ** 2).mean(-1) * mask
        return err.sum(1) / mask.sum(1).clamp(min=1)


def _batched_errors(model, X, L, batch=512):
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb, lb = torch.tensor(X[i:i + batch]), torch.tensor(L[i:i + batch])
            recon, _ = model(xb, lb)
            out.append(masked_mse(recon, xb, lb).numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


class TemporalEngine:
    def __init__(self, iforest, tau_if, gs_mean, gs_std, model=None, tau_nn=None, meta=None):
        self.iforest, self.tau_if = iforest, float(tau_if)
        self.gs_mean, self.gs_std = np.asarray(gs_mean, np.float32), np.asarray(gs_std, np.float32)
        self.model, self.tau_nn = model, (None if tau_nn is None else float(tau_nn))
        self.meta = meta or {}

    @property
    def mode(self):
        return "neural" if self.model is not None else "baseline"

    @classmethod
    def fit(cls, X, lengths, epochs=40, lr=1e-3, batch=128, patience=6, val_frac=0.2,
            quantile=0.975, hidden=64, latent=32, seed=0, use_torch=True, verbose=True):
        """X, lengths: histories of GENUINE accounts with enough posts."""
        X, L = np.asarray(X, np.float32), np.asarray(lengths, np.int64)
        keep = L >= 2
        X, L = X[keep], L[keep]
        tr, va = split_indices(len(X), val_frac, seed)

        gs = gap_statistics(X, L)
        gs_mean, gs_std = gs[tr].mean(0), gs[tr].std(0) + 1e-6
        iforest = IsolationForest(n_estimators=300, random_state=seed).fit((gs[tr] - gs_mean) / gs_std)
        tau_if = float(np.quantile(-iforest.score_samples((gs[va] - gs_mean) / gs_std), quantile))
        meta = {"quantile": quantile, "hidden": hidden, "latent": latent, "seq_len": int(X.shape[1]),
                "n_train": int(len(tr))}
        model = tau_nn = None
        if use_torch and HAS_TORCH:
            torch.manual_seed(seed)
            model = LSTMAutoencoder(X.shape[2], hidden, latent)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            xt, lt = torch.tensor(X[tr]), torch.tensor(L[tr])
            best, best_state, bad, hist = float("inf"), None, 0, []
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(len(xt))
                for i in range(0, len(xt), batch):
                    b = perm[i:i + batch]
                    recon, _ = model(xt[b], lt[b])
                    loss = masked_mse(recon, xt[b], lt[b]).mean()
                    opt.zero_grad()
                    loss.backward()                      # backpropagation through time
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                vl = float(_batched_errors(model, X[va], L[va]).mean())
                hist.append(round(vl, 7))
                if verbose:
                    print(f"    epoch {ep:>3}  val masked MSE {vl:.5f}")
                if vl < best - 1e-6:
                    best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
            model.load_state_dict(best_state)
            tau_nn = float(np.quantile(_batched_errors(model, X[va], L[va]), quantile))
            meta.update({"best_val_mse": best, "epochs_run": ep + 1, "history": hist})
        return cls(iforest, tau_if, gs_mean, gs_std, model, tau_nn, meta)

    def scores(self, X, lengths, min_len=8, mode=None):
        """Rhythm anomaly ratio per account; 0 where history is too short."""
        mode = mode or self.mode
        X, L = np.asarray(X, np.float32), np.asarray(lengths, np.int64)
        out = np.zeros(len(X), np.float32)
        ok = L >= min_len
        if not ok.any():
            return out
        if mode == "neural" and self.model is not None:
            out[ok] = _batched_errors(self.model, X[ok], L[ok]) / self.tau_nn
        else:
            gs = (gap_statistics(X[ok], L[ok]) - self.gs_mean) / self.gs_std
            out[ok] = -self.iforest.score_samples(gs) / self.tau_if
        return out

    def save(self, models_dir):
        d = Path(models_dir)
        d.mkdir(parents=True, exist_ok=True)
        meta = dict(self.meta, tau_if=self.tau_if, tau_nn=self.tau_nn,
                    gs_mean=self.gs_mean.tolist(), gs_std=self.gs_std.tolist())
        (d / "temporal.json").write_text(json.dumps(meta, indent=2))
        with open(d / "temporal_iforest.pkl", "wb") as f:
            pickle.dump(self.iforest, f)
        if self.model is not None:
            torch.save(self.model.state_dict(), d / "temporal.pt")

    @classmethod
    def load(cls, models_dir):
        d = Path(models_dir)
        meta = json.loads((d / "temporal.json").read_text())
        with open(d / "temporal_iforest.pkl", "rb") as f:
            iforest = pickle.load(f)
        model = None
        if HAS_TORCH and (d / "temporal.pt").exists() and meta.get("tau_nn") is not None:
            model = LSTMAutoencoder(3, meta["hidden"], meta["latent"])
            model.load_state_dict(torch.load(d / "temporal.pt", map_location="cpu"))
            model.eval()
        return cls(iforest, meta["tau_if"], meta["gs_mean"], meta["gs_std"], model,
                   meta.get("tau_nn"), meta)
