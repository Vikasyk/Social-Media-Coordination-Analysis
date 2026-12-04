"""ECHO API for the React frontend.

    python -m uvicorn api.server:app --port 8000

Endpoints
  GET  /api/status                 engines in use, training reports, presets, topics, thresholds
  POST /api/analyze/synthetic      {"preset": "demo", "topic": "#novaphone", "seed": 42}
  POST /api/analyze/upload         multipart: posts (CSV, required), accounts (CSV, optional)
  POST /api/analyze/folder         {"path": "data/processed/bsky"}

If frontend/dist exists (after `npm run build`), the built app is served at http://localhost:8000
"""
import io
import json
import sys
import threading
import warnings
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
warnings.simplefilter("ignore")

import pandas as pd  # noqa: E402
from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from echo.api_payload import build_payload  # noqa: E402
from echo.config import load_config, resolve  # noqa: E402
from echo.io import load_table  # noqa: E402
from echo.pipeline import EchoPipeline  # noqa: E402
from echo.synth import text as T  # noqa: E402
from echo.synth.generator import PRESETS, make_dataset  # noqa: E402

app = FastAPI(title="ECHO API", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_PIPE = None
_LOCK = threading.Lock()


def pipeline():
    global _PIPE
    with _LOCK:
        if _PIPE is None:
            cfg = load_config()
            models = resolve(cfg["paths"]["models"])
            if not (models / "authenticity.json").exists():
                import train_all
                train_all.run(quick=True)
            _PIPE = EchoPipeline.load(models, cfg)
        return _PIPE


def _reports():
    models = resolve(load_config()["paths"]["models"])
    out = {}
    for f in sorted(models.glob("report_*.json")):
        try:
            out[f.stem.replace("report_", "")] = json.loads(f.read_text())
        except ValueError:
            pass
    return out


class SyntheticRequest(BaseModel):
    preset: str = "demo"
    topic: str = "#novaphone"
    seed: int = 42


class FolderRequest(BaseModel):
    path: str


@app.get("/api/status")
def status():
    pipe = pipeline()
    return {"modes": pipe.modes(), "reports": _reports(), "presets": sorted(PRESETS),
            "topics": list(T.TOPICS), "decision": pipe.cfg["decision"]}


def _run(posts, accounts, t0=None, t1=None, source=""):
    try:
        report = pipeline().run(posts, accounts, t0, t1, log=lambda *a: None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return build_payload(report, source)


@app.post("/api/analyze/synthetic")
def analyze_synthetic(req: SyntheticRequest):
    if req.preset not in PRESETS:
        raise HTTPException(400, f"Unknown preset '{req.preset}'. Choose one of {sorted(PRESETS)}.")
    if req.topic not in T.TOPICS:
        raise HTTPException(400, f"Unknown topic '{req.topic}'. Choose one of {list(T.TOPICS)}.")
    acc, posts, info = make_dataset(req.preset, seed=req.seed, topic=req.topic)
    return _run(posts, acc, info["t0"], info["t1"],
                f"Synthetic scenario '{req.preset}', topic {req.topic}, seed {req.seed}")


@app.post("/api/analyze/upload")
def analyze_upload(posts: UploadFile = File(...), accounts: Optional[UploadFile] = File(None)):
    try:
        p = pd.read_csv(io.BytesIO(posts.file.read()))
        a = pd.read_csv(io.BytesIO(accounts.file.read())) if accounts is not None else \
            pd.DataFrame({"account_id": p["account_id"].unique()})
    except Exception as e:
        raise HTTPException(400, f"Could not read the CSV files: {e}")
    return _run(p, a, source=f"Uploaded file {posts.filename}")


@app.post("/api/analyze/folder")
def analyze_folder(req: FolderRequest):
    d = resolve(req.path)
    try:
        posts = load_table(d / "posts")
    except FileNotFoundError:
        raise HTTPException(404, f"No posts table in {d}. Expected posts.parquet, posts.pkl or posts.csv.")
    try:
        acc = load_table(d / "accounts")
    except FileNotFoundError:
        acc = pd.DataFrame({"account_id": posts["account_id"].unique()})
    t0 = t1 = None
    info = d / "info.json"
    if info.exists():  # saved synthetic datasets record their analysis window
        meta = json.loads(info.read_text())
        t0, t1 = meta.get("t0"), meta.get("t1")
    return _run(posts, acc, t0, t1, source=f"Dataset folder {req.path}")


DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=str(DIST), html=True), name="ui")
