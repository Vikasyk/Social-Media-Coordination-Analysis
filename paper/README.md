# ECHO research paper (IEEE conference, LaTeX)

| File | What it is |
|---|---|
| `echo_paper.tex` | The paper: method, 6 theorems + lemmas/propositions with full proofs, experiments, limitations |
| `references.bib` | Bibliography (23 references) |
| `run_experiments.py` | Runs every experiment and writes all figures, tables and numbers into `generated/` |
| `generated/macros.tex` | Every number quoted in the text (the paper never hard-codes a result) |
| `generated/tables/*.tex` | 8 tables (booktabs) |
| `generated/figures/*.pdf` | 14 figures (vector PDF for LaTeX, PNG copies for slides) |
| `make_overleaf_zip.py` | Packs the files Overleaf needs into `echo_paper_overleaf.zip` |
| `ECHO_paper_preview_baseline.pdf` | Preview compiled from a quick run **without PyTorch** (neural numbers show as "--") |

## 1. Produce the final numbers (on the laptop, with PyTorch)

From the `ECHO` folder, with the virtual environment active:

```
.venv\Scripts\activate
python paper\run_experiments.py
```

Full mode trains the profile autoencoder, the LSTM autoencoder and the attention network from scratch,
then runs all experiments. It takes roughly 10 to 30 minutes on a laptop CPU. `--quick` gives a
2-minute test run. `--only bounds runtime` reruns single experiments and keeps the other numbers.

Check the console: every experiment should print `ok`. The first line shows `PyTorch: True` and the
encoder name (the MiniLM encoder if `sentence-transformers` and the model are installed, otherwise `hashing`).

## 2. Compile on Overleaf

```
python paper\make_overleaf_zip.py
```

On overleaf.com: **New Project > Upload Project**, choose `paper\echo_paper_overleaf.zip`, open
`echo_paper.tex`, and press Recompile. Overleaf has `IEEEtran.cls`, so the paper uses the official IEEE
conference layout. (Without IEEEtran the same file falls back to a two-column article with IEEE margins,
which is how the preview PDF was built.)

## 3. Before submitting

* Fill in the author block (department, institution, city, country, email) and add co-authors.
* Read the "Run configuration" paragraph in Section VI: it states which run produced the numbers.
  Delete it for the camera-ready version if your venue does not want it.
* Every sentence that states a result reads its number from `generated/macros.tex`. If you rerun the
  experiments, re-upload `generated/` (or the new zip) and recompile; do not edit numbers by hand.

## What is proved (Section V)

| Result | Statement |
|---|---|
| Lemma 1 | Two offset co-timing grids link every post pair closer than 30 s and never pairs 60 s apart |
| Theorem 1 | Synchrony of independent accounts lies in [a/(2B-a), a/B] |
| Lemma 2 | Exact expected bin overlap under a random grid phase |
| Theorem 2 | Jitter law: closed-form campaign synchrony J_inf(sigma), E J >= J_inf, J -> J_inf |
| Corollary 1 | J_inf ~ 12.7 s / sigma; critical jitter sigma* beyond which a campaign looks like chance |
| Lemma 3 | Mean pairwise cosine in O(n d) |
| Theorem 3 | The Monte Carlo permutation p-value is valid (ties included) |
| Theorem 4 | Conformal threshold gives false-positive rate <= alpha per engine |
| Theorem 5 | P(genuine movement labelled CIB) <= exp(-2 n delta^2) |
| Theorem 6 | P(inauthentic group escapes) <= exp(-2 n (beta - f*)^2) |
| Proposition 1 | The attention network is permutation- and padding-invariant |
| Proposition 2 | The fusion loss is strictly convex; step size condition for gradient descent |
| Proposition 3 | Errors smaller than the review band never swap a CIB verdict for a benign one |

Section VI checks each of these numerically (figures 2 to 5, tables I to III).
