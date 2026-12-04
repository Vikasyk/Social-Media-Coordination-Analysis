# ECHO: coordinated inauthentic behaviour vs grassroots movements

ECHO groups social media accounts into candidate clusters and gives every cluster two
independent scores:

* **Coordination C**: how much more synchronised, scripted and interlinked the cluster is
  than random accounts posting about the same topic in the same window.
* **Authenticity A**: how much its accounts look like real, independent people.

High C + high A = **grassroots movement**. High C + low A = **CIB, escalate to a reviewer**.
Clusters near a threshold go to **human review**.

| Engine | Neural network | Classical baseline (kept for comparison) |
|---|---|---|
| Temporal | LSTM sequence autoencoder over each account's posting rhythm (+ pairwise synchrony on a shared clock) | Isolation Forest on gap statistics |
| Content | Multilingual sentence encoder + attention pooling network | Mean pairwise cosine similarity |
| Authenticity | Profile autoencoder (10-32-16-4-16-32-10) trained on genuine accounts only | Isolation Forest |
| Fusion | Single sigmoid neuron trained with binary cross-entropy | Hand-set weights |

Without PyTorch every engine falls back to its baseline, so the system always runs.

---

## 1. Setup (Windows)

Use Python 3.10, 3.11 or 3.12. Open a terminal in this folder (`Desktop\ANNEL\ECHO`):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

(macOS / Linux: `source .venv/bin/activate`.) The first run downloads the sentence model
(`paraphrase-multilingual-MiniLM-L12-v2`) from Hugging Face, so you need internet once.

## 2. Check everything works

```
python tests/smoke_test.py
```

Expect `ALL GOOD`. With PyTorch installed this also trains each neural engine for a few
epochs, which proves the LSTM, attention and autoencoder code runs on your machine.

## 3. Train the engines

```
python training/train_all.py            # full training, about 5-15 minutes on a laptop CPU
python training/train_all.py --quick    # fast version for a first try
```

Models and training reports (ROC-AUC of each neural engine vs its baseline) are written to
`models/`. You can also train one engine at a time:

```
python training/train_authenticity.py
python training/train_temporal.py
python training/train_content.py
python training/train_fusion.py         # run this last: it uses the other three
```

## 4. Run the app (React frontend + Python API)

You also need **Node.js** (LTS, from https://nodejs.org). Check with `node -v`.

**One click (Windows):** double-click `start_echo.bat`. It starts the API in its own window,
installs the frontend packages on the first run, and opens http://localhost:5173.

**By hand** (two terminals, both in the ECHO folder):

```
# terminal 1: the API (uses your trained models)
.venv\Scripts\activate
python -m uvicorn api.server:app --port 8000

# terminal 2: the React app
cd frontend
npm install          # first time only
npm run dev          # open http://localhost:5173
```

**Single server for the demo day:** run `npm run build` inside `frontend` once. The API then
serves the built app itself, so you only need terminal 1 and http://localhost:8000.

What the app shows:

* **Posting activity**: every cluster's posts on one shared clock. Campaign waves show up as
  tall, thin spikes; genuine reactions spread out.
* **Decision map**: coordination against authenticity. Drag the dotted threshold lines (or
  focus one and use the arrow keys) and every verdict updates live.
* **Case file** for the selected cluster: verdict and reasons, who posted when, how the
  accounts are linked, the signals behind both scores, evidence posts, and the account table.

Other ways to run ECHO:

```
python run_demo.py                      # prints every cluster, its verdict and the reasons
python evaluate.py                      # many datasets + engine ablations -> data/reports/
```

## 5. Real data

**Cresci-2017** (bot accounts, academic use only): download it from the Bot Repository
(Indiana University OSoMe), unzip into `data/raw/cresci-2017`, then

```
python -m echo.ingest.cresci --root data/raw/cresci-2017 --out data/processed/cresci
python training/train_all.py --source cresci
```

**Bluesky live stream** (public, no API key):

```
python -m echo.ingest.bluesky_stream collect --keyword "#yourtopic" --limit 5000
python -m echo.ingest.bluesky_stream convert --raw data/raw/bsky.jsonl --out data/processed/bsky
```

Then in the app choose **Dataset folder** and enter `data/processed/bsky`.

**Your own CSVs:** use the unified schema (`echo/ingest/schema.py`) and either the
app's **Upload CSV** option or `python run_demo.py --posts posts.csv --accounts accounts.csv`.
Without an accounts file ECHO cannot judge authenticity, so coordinated clusters go to human review.

## 6. Synthetic scenarios

`python -m echo.synth --preset demo --seed 42` writes a labelled dataset with:
organic chatter, a grassroots reaction to an event, an easy campaign, a paraphrased
campaign, an aged-account campaign and paid humans (a known limitation).

## Project layout

```
echo/ingest     schema, Cresci-2017 loader, Bluesky collector
echo/synth      synthetic text and scenario generator
echo/features   timing, text embeddings, profile features
echo/graph      account graph, Louvain clusters, network statistics
echo/engines    authenticity, temporal and content engines (PyTorch + baselines)
echo/scoring    baseline z-scores, fusion neuron, 2x2 decision, explanations
echo/pipeline.py  end-to-end analysis
echo/api_payload.py  JSON the frontend renders
api/server.py   FastAPI service       frontend/  React app (Vite)
training/       training scripts      tests/     smoke test
models/         trained weights and training reports
```

## Troubleshooting

* `PyTorch not installed`: run `pip install torch`, then retrain.
* `Sentence model ... unavailable`: check your internet connection for the first download.
  ECHO falls back to a hashing encoder that cannot detect real paraphrasing.
* `content model was trained with encoder ...`: you changed the encoder; rerun
  `python training/train_content.py` and `python training/train_fusion.py`.
* `Can't reach the ECHO API` in the app: start terminal 1 (`python -m uvicorn api.server:app --port 8000`).
* `npm` is not recognised: install Node.js LTS from https://nodejs.org, then open a new terminal.
* Results on synthetic data are optimistic upper bounds. Report them next to real-data results.
