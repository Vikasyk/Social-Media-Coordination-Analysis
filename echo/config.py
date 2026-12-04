"""Load config.yaml on top of built-in defaults."""
import copy
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "features": {"bin_sec": 30, "tolerance_bins": 1, "tight_sec": 10, "history_len": 64,
                 "min_history": 8, "encoder": "paraphrase-multilingual-MiniLM-L12-v2"},
    "graph": {"dt_sec": 60, "min_weight": 2.0, "min_cluster": 5, "max_group": 300,
              "use_text_edges": True, "text_sim": 0.9, "resolution": 1.0, "seed": 7},
    "baseline": {"n_draws": 200, "n_draws_slow": 50, "max_posts": 300, "seed": 0},
    "decision": {"tc": 0.5, "ta": 0.5, "review_band": 0.08, "alpha": 0.3},
    "paths": {"models": "models", "data": "data"},
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    if path.exists() and yaml is not None:
        with open(path, encoding="utf-8") as f:
            return _merge(DEFAULTS, yaml.safe_load(f) or {})
    return copy.deepcopy(DEFAULTS)


def resolve(p):
    """Paths in the config are relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
