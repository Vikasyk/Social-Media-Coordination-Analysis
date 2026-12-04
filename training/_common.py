"""Shared helpers so every training script runs from the project root:
    python training/train_all.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def write_report(models_dir, name, report):
    d = Path(models_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"report_{name}.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"  saved models/report_{name}.json")
