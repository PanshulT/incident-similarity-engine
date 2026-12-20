# Incident Similarity Engine

[![tests](https://github.com/PanshulT/incident-similarity-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/PanshulT/incident-similarity-engine/actions/workflows/tests.yml)

A hybrid retrieval engine that finds **historically similar explosive-incident reports** from a free-text description, sparse structured fields, or both. It returns ranked matches with **explanations at the text, field and feature level**.

Built during a research internship at **Carnot Research Pvt. Ltd.** (May–July 2026) as a decision-support module. It was designed to plug into a national IED data-management portal, so analysts can compare a new incident against past cases faster.

![Web UI: a query, the fields extracted from it, and ranked, explained matches](docs/ui_screenshot.png)
*Screenshot taken on the bundled **synthetic** sample dataset. The real corpus (~25k incidents) is private and not part of this repository.*

---

## Why hybrid?

Real incident records are messy. The narrative text is usually the richest signal, structured fields are often missing or labelled inconsistently, and reports are written in English, Hindi, or a mix of both. No single similarity measure works well here, so the engine combines several:

```mermaid
flowchart LR
    Q[Query<br/>text and/or fields] --> X[NLP field extraction<br/>aliases · fuzzy · regex · EN/HI]
    Q --> E["Multilingual embeddings<br/>paraphrase-multilingual-MiniLM-L12-v2"]
    Q --> B["BM25 lexical search<br/>+ Hindi→English expansion"]
    E & B --> H["Hybrid text score<br/>0.75·emb + 0.25·bm25"]
    H --> C[Top-N candidate pool]
    X --> G[Sparse weighted Gower<br/>missing fields ignored, coverage-scaled]
    C & G --> R["Rerank<br/>α·structured + (1−α)·text"]
    R --> O[Ranked matches<br/>+ explanations, confidence,<br/>anomaly flag, network consensus]
```

| Stage | What it does |
|---|---|
| **Field extraction** | Pulls device type, trigger, target, state, district, region and casualty counts out of free text. It combines alias dictionaries, RapidFuzz fuzzy matching and regex, with Devanagari support. Each field carries a confidence and a source. |
| **Canonicalisation** | Maps the many spellings of one value (e.g. `crude bomb`, `cane bomb` → `Bomb`) to one canonical label before scoring. |
| **Semantic retrieval** | Multilingual sentence embeddings, so Hindi queries can retrieve English reports and vice versa. |
| **Lexical retrieval** | BM25 over the narrative plus enriched fields, with Hindi→English term expansion. BM25 is automatically down-weighted for Devanagari queries. |
| **Sparse Gower reranking** | Weighted Gower-style distance where a missing or `Unknown` value **neither penalises nor rewards** a match. The score is scaled by *coverage*: the share of the query's weight that could actually be compared. |
| **Adaptive blend (α)** | 0.2 for text-only queries, 0.5 when an analyst also sets fields by hand, 1.0 for structured-only queries. |
| **Explainability** | For each match: the score breakdown, matched, mismatched and ignored fields with their contribution, and the overlapping keywords. |
| **Incremental caches** | Extracted features and corpus embeddings are cached per row. A stable row key plus a content hash means that only new or changed rows are recomputed after a data refresh. |

## API

FastAPI + Pydantic, served together with a single-page web UI.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/match` | Ranked similar incidents (text and/or fields, hard filters, `top_k`) |
| `POST` | `/api/v1/extract` | Preview the fields extracted from text |
| `GET` | `/api/v1/stats` | Corpus size, weights, tuning, cache status, duplicate summary |
| `GET` | `/api/v1/dropdown-options` | Valid values for structured fields |
| `GET` | `/api/v1/health` | Liveness, record count, embedding device |

```bash
curl -X POST localhost:8001/api/v1/match -H 'content-type: application/json' -d '{
  "incident_text": "Pressure-activated IED exploded near a patrol in Sukma; 2 jawans injured",
  "filter_date_from": "2020-01-01",
  "top_k": 5
}'
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py            # http://127.0.0.1:8001
```

The engine uses the bundled synthetic dataset (`data/sample_incidents.csv`) unless a real one is provided. The embedding model is downloaded on first run.

| Variable | Default | Purpose |
|---|---|---|
| `ISE_DATA_CSV` | `data/incidents_final.csv` if present, else the sample | Incident corpus |
| `ISE_CACHE_DIR` | `models/` | Feature and embedding caches |
| `ISE_LOG_DIR` | `logs/` | Query metadata log (no query text is stored) |
| `ISE_EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Sentence-transformer model |
| `ISE_HOST` / `ISE_PORT` / `ISE_RELOAD` | `127.0.0.1` / `8001` / `0` | Server |
| `EMBEDDING_DEVICE` | auto (`cuda` if available) | Force `cpu` or `cuda` |

Retrieval weights, α values, candidate pool size and the optional cross-encoder reranker are set in [`config/tuning.json`](config/tuning.json).

## Evaluation and tests

```bash
pip install -r requirements-dev.txt && pytest -q     # 17 tests, no model download
python scripts/evaluate_retrieval.py                 # precision/recall@k, top-1 on a labelled query set
```

The tests cover BM25, canonicalisation, English and Hindi extraction, sparse Gower, the end-to-end pipeline (text, structured-only and filtered queries) and every API route. They use a deterministic hashing embedder so they run offline in under a second. See [`evaluation/README.md`](evaluation/README.md) for the labelled-query format.

## Project structure

```
app/
├── api/routes.py          REST endpoints
├── engine/
│   ├── pipeline.py        retrieval → rerank → explain orchestration
│   ├── extractor.py       NLP field extraction (EN/HI)
│   ├── canonicalizer.py   label normalisation
│   ├── embedder.py        sentence-transformer wrapper
│   ├── bm25.py            lexical index + overlap explanations
│   ├── gower.py           sparse weighted Gower distance
│   ├── cache_manager.py   incremental feature/embedding caches
│   ├── postprocessor.py   confidence, anomaly flag, network consensus
│   └── reranker.py        optional cross-encoder
├── schemas/incident.py    Pydantic request models
└── static/                web UI
scripts/                   cache building, evaluation, sample-data generator
tests/                     pytest suite
```

## Data and privacy

The production dataset, its derived caches and the internship reports are **not** included. The data contains operational and personal information. Everything in `data/` is synthetic, generated by [`scripts/make_sample_data.py`](scripts/make_sample_data.py). The code is published with the permission of Carnot Research.

## Acknowledgements

Supervised by Pranav Kanire (Software Development Engineer, Carnot Research Pvt. Ltd.).
