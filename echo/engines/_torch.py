"""Import PyTorch if it is installed. Without it, every engine falls back to its
classical baseline, so the pipeline still runs (useful for quick tests)."""
try:
    import torch
    from torch import nn
    HAS_TORCH = True
except Exception:  # ImportError, or a broken install
    torch = None
    nn = None
    HAS_TORCH = False


def split_indices(n, val_frac, seed):
    import numpy as np
    idx = np.random.default_rng(seed).permutation(n)
    k = max(1, int(round(n * val_frac)))
    return idx[k:], idx[:k]
