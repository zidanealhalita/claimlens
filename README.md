# 🛡️ ClaimLens — Insurance Claim Triage & Multilingual Policy Search

**Author:** Muhammad Zidane Alhalita

A Streamlit app that reads a free-text insurance claim (**English or Indonesian**) and predicts its
**category**, **priority** and a **suspicion (fraud-signal) score** — highlighting the words that drove
the score — and answers policy questions such as *"Apakah banjir ditanggung?"* with **multilingual
semantic search** over policy clauses.

> **Ringkasan (ID):** aplikasi Streamlit untuk triase klaim asuransi dari narasi bebas (Inggris/Indonesia):
> prediksi kategori (5 kelas), prioritas (Low/Medium/High), skor kecurigaan beserta kata pemicunya,
> evaluasi macro-F1, dan pencarian top-3 klausul polis dengan embedding multibahasa. Antarmuka bisa
> diganti Indonesia/Inggris dari sidebar.

## Features

| Requirement | Where in the app |
|---|---|
| 1. Claim narrative input (EN/ID) | **🔎 Claim Analysis** — text box, language auto-detected |
| 2. Three predictions: category (5 classes), priority (L/M/H), suspicion score | Three metric cards + per-class probabilities |
| 3. Explanation: words that trigger the suspicion score | Red/green highlighted narrative + trigger-word tables + raw n-gram contributions |
| 4. Model evaluation with macro-F1 vs. reference (0.97 / 0.93 / 0.89) | **📊 Model Evaluation** — table, chart, confusion matrices, per-class metrics, per-language F1 |
| 5. Clause search with multilingual embeddings, top-3 | **📚 Policy Clause Search** — similarity bars, EN original + ID translation |
| 6. Example inputs in Indonesian and English | One-click buttons for 4 claims + 4 questions per language |

Extras: triage recommendation rule (fast-track / verify / standard), adjustable suspicion threshold,
"find clauses relevant to this claim" button, **batch CSV scoring** with download, ID/EN interface toggle.

## Results

Evaluation protocol: 5-fold `StratifiedGroupKFold`, **grouped by identical narrative** (the CSV has
628 exact-duplicate rows out of 2,000 that would otherwise leak between train and test). The
suspicion threshold is tuned in an *inner* CV on each fold's training data only.

| Task | Macro-F1 (this model) | Reference |
|---|---|---|
| Category (5 classes) | **0.967** | 0.97 |
| Priority (Low/Medium/High) | **0.931** | 0.93 |
| Suspicious (0/1) | **0.887** | 0.89 |

![F1 vs reference](docs/f1_vs_reference.png)
![Confusion matrices](docs/confusion_matrices.png)

Numbers are stored in `artifacts/metrics.json`; regenerate with `python train.py`.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Models train in about a second at start-up. The first click on **“Load embedding model”** downloads the
multilingual sentence-embedding model once (cached afterwards).

## Deploy (GitHub → Streamlit Community Cloud)

1. Create a GitHub repository and push this folder (`git init && git add . && git commit -m "ClaimLens" && git push`).
2. Go to <https://share.streamlit.io>, choose **New app**, select the repository, branch `main`, main file **`app.py`**.
3. Deploy. In the *Policy Clause Search* tab you should see a green banner
   *“Embedding model active: fastembed · paraphrase-multilingual-MiniLM-L12-v2”*.
   If you see the yellow *fallback* banner instead, the model could not be downloaded; the banner lists
   the reason, and the app still works with lexical search.

Optional: `CLAIMLENS_BACKEND=sentence-transformers` (add `sentence-transformers` to `requirements.txt`) or
`CLAIMLENS_BACKEND=lexical` to force a backend.

## How it works

* **Classifiers** — TF-IDF (word 1–2-grams; plus character 2–5-grams for category) + logistic regression
  for each task. The suspicion model uses binary TF-IDF and balanced class weights.
* **Explanation** — for a linear model the log-odds are exactly
  `intercept + Σ (tf-idf × coefficient)` over the n-grams present (verified in the unit tests). Each
  n-gram's contribution is split across the words it covers; red = pushes suspicion up, green =
  reassuring. Weak contributors are left uncoloured.
* **Threshold** — chosen to maximise macro-F1 by cross-validation, adjustable in the sidebar.
* **Clause search** — each clause is embedded (English text and an Indonesian rendering) with
  `paraphrase-multilingual-MiniLM-L12-v2`; a question in either language is ranked by cosine
  similarity and the top 3 are shown.

## Project structure

```
app.py                      Streamlit UI (5 tabs)
train.py                    re-run evaluation → artifacts/metrics.json
claimlens/
  models.py                 pipelines, grouped nested CV, prediction, explanation
  search.py                 embedding backends (+ lexical fallback), clause ranking
  text.py  i18n.py  samples.py  clauses_id.py
data/                       proyek2_claims_text.csv, proyek2_policy_clauses.csv
artifacts/metrics.json      cached evaluation report
tests/test_core.py          unit tests (python -m pytest -q)
docs/                       README figures
```

## Data & limitations

* The claims data is **synthetic and template-driven**: narratives are assembled from a limited set of
  sentences. High scores reflect that regularity; they are not a promise about real claims.
  Free-form wording is still handled (category is usually right) but with lower confidence.
* The suspicion label depends on a few red-flag sentences (new policy, no police report, lost photos,
  urgent cash demand) and on reassuring ones; labels also contain noise (identical narratives with
  different labels), which caps the achievable macro-F1 for that task.
* "Suspicious" is a **signal for human review**, not a fraud verdict. Policy clauses and their Indonesian
  translations are illustrative, not legal or insurance advice.

## Tests

```bash
python -m pytest -q        # or: python tests/test_core.py
```

## License

MIT © 2026 Muhammad Zidane Alhalita
