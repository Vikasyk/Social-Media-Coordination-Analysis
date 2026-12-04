"""Content Engine: is a cluster's messaging scripted?

Every post is embedded by a sentence encoder (features/text.py). Then:
Neural:   attention pooling network. Attention scores each post, the softmax-weighted
          average plus the cluster's mean pairwise similarity go through a small MLP that
          outputs P(templated). Trained with binary cross-entropy on synthetic clusters
          (templated campaign text = 1, organic same-topic text = 0) across many topics.
          The attention weights pick the evidence posts.
Baseline: mean pairwise cosine similarity; evidence = most central posts.
"""
import copy
import json
from pathlib import Path

import numpy as np

from ..features.text import centrality, mean_pairwise_cosine
from ._torch import HAS_TORCH, nn, split_indices, torch

if HAS_TORCH:
    import torch.nn.functional as F

    class AttentionPooling(nn.Module):
        """E: (batch, n_posts, d), mask: (batch, n_posts) bool -> logit (batch,), weights."""

        def __init__(self, d=384, h=128, dropout=0.2):
            super().__init__()
            self.score = nn.Sequential(nn.Linear(d, h), nn.Tanh(), nn.Linear(h, 1))
            self.head = nn.Sequential(nn.Linear(d + 1, 64), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(64, 1))

        def forward(self, E, mask):
            a = self.score(E).squeeze(-1)                       # (B, N)
            a = a.masked_fill(~mask, float("-inf"))
            w = torch.softmax(a, dim=1)                         # attention weights
            pooled = torch.bmm(w.unsqueeze(1), E).squeeze(1)    # (B, d)
            En = F.normalize(E, dim=-1) * mask.unsqueeze(-1).float()
            S = En @ En.transpose(1, 2)                         # pairwise cosine
            n = mask.sum(1).clamp(min=2).float()
            mean_sim = (S.sum((1, 2)) - mask.sum(1).float()) / (n * (n - 1))
            logit = self.head(torch.cat([pooled, mean_sim.unsqueeze(1)], dim=1))
            return logit.squeeze(1), w


def _pad(clusters, idx, max_posts, d):
    n = max(min(len(clusters[i]), max_posts) for i in idx)
    E = np.zeros((len(idx), n, d), np.float32)
    M = np.zeros((len(idx), n), bool)
    for j, i in enumerate(idx):
        c = clusters[i][:max_posts]
        E[j, :len(c)] = c
        M[j, :len(c)] = True
    return torch.tensor(E), torch.tensor(M)


class ContentEngine:
    def __init__(self, model=None, d=384, encoder_name=None, max_posts=64, meta=None):
        self.model, self.d, self.encoder_name, self.max_posts = model, d, encoder_name, max_posts
        self.meta = meta or {}

    @property
    def mode(self):
        return "neural" if self.model is not None else "baseline"

    def analyse(self, E, seed=0):
        """E: (n_posts, d) unit-norm embeddings of one cluster.
        Returns dict(mean_cosine, coherence (P(templated) or None), weights per post)."""
        n = len(E)
        out = {"mean_cosine": mean_pairwise_cosine(E), "coherence": None,
               "weights": np.zeros(n, np.float32)}
        if n == 0:
            return out
        if self.model is None or E.shape[1] != self.d:
            c = centrality(E)
            out["weights"] = (c - c.min()) / (c.max() - c.min() + 1e-9)
            return out
        rows = np.arange(n)
        if n > self.max_posts:
            rows = np.sort(np.random.default_rng(seed).choice(n, self.max_posts, replace=False))
        with torch.no_grad():
            logit, w = self.model(torch.tensor(E[rows][None]), torch.ones(1, len(rows), dtype=torch.bool))
        out["coherence"] = float(torch.sigmoid(logit)[0])
        out["weights"][rows] = w[0].numpy()
        return out

    @classmethod
    def fit(cls, clusters, labels, encoder_name, epochs=30, lr=1e-3, batch=32, val_frac=0.2,
            max_posts=64, seed=0, verbose=True, val_clusters=None, val_labels=None):
        if not HAS_TORCH:
            print("  PyTorch not installed: content model not trained (baseline mode).")
            return cls(None, clusters[0].shape[1], encoder_name, max_posts)
        y = np.asarray(labels, np.float32)
        d = clusters[0].shape[1]
        if val_clusters is None:
            tr, va = split_indices(len(clusters), val_frac, seed)
            tr_c, va_c, tr_y, va_y = [clusters[i] for i in tr], [clusters[i] for i in va], y[tr], y[va]
        else:
            tr_c, tr_y, va_c, va_y = clusters, y, val_clusters, np.asarray(val_labels, np.float32)
        torch.manual_seed(seed)
        model = AttentionPooling(d)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        lossf = nn.BCEWithLogitsLoss()
        rng = np.random.default_rng(seed)
        best, best_state, hist = -1.0, None, []
        for ep in range(epochs):
            model.train()
            perm = rng.permutation(len(tr_c))
            for i in range(0, len(perm), batch):
                idx = perm[i:i + batch]
                E, M = _pad(tr_c, idx, max_posts, d)
                logit, _ = model(E, M)
                loss = lossf(logit, torch.tensor(tr_y[idx]))
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                preds = []
                for i in range(0, len(va_c), 64):
                    idx = np.arange(i, min(i + 64, len(va_c)))
                    E, M = _pad(va_c, idx, max_posts, d)
                    preds.append(torch.sigmoid(model(E, M)[0]).numpy())
                p = np.concatenate(preds)
            acc = float(((p > 0.5) == (va_y > 0.5)).mean())
            hist.append(round(acc, 4))
            if verbose:
                print(f"    epoch {ep:>3}  val accuracy {acc:.3f}")
            if acc > best:
                best, best_state = acc, copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        model.eval()
        return cls(model, d, encoder_name, max_posts,
                   {"val_accuracy": best, "epochs": epochs, "history": hist})

    def save(self, models_dir):
        d = Path(models_dir)
        d.mkdir(parents=True, exist_ok=True)
        meta = dict(self.meta, d=self.d, encoder=self.encoder_name, max_posts=self.max_posts)
        (d / "content.json").write_text(json.dumps(meta, indent=2))
        if self.model is not None:
            torch.save(self.model.state_dict(), d / "content.pt")

    @classmethod
    def load(cls, models_dir, encoder_name=None):
        d = Path(models_dir)
        p = d / "content.json"
        if not p.exists():
            return cls(None, encoder_name=encoder_name)
        meta = json.loads(p.read_text())
        model = None
        if HAS_TORCH and (d / "content.pt").exists():
            if encoder_name and meta.get("encoder") != encoder_name:
                print(f"  content model was trained with encoder '{meta.get('encoder')}' but the "
                      f"pipeline uses '{encoder_name}': retrain it (training/train_content.py). "
                      "Using the baseline for now.")
            else:
                model = AttentionPooling(meta["d"])
                model.load_state_dict(torch.load(d / "content.pt", map_location="cpu"))
                model.eval()
        return cls(model, meta["d"], meta.get("encoder"), meta.get("max_posts", 64), meta)
