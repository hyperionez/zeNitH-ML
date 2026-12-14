# zeNitH-ML

[![ci](https://github.com/hyperionez/zeNitH-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/hyperionez/zeNitH-ML/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

The Python side of **zeNitH**, a crypto portfolio ledger whose history can be proven to have never been altered.

This repository has three jobs:

1. **Reference oracle.** A plain Python implementation of zeNitH's bookkeeping and hashing rules. The Rust backend in [`zeNitH-BE`](https://github.com/hyperionez/zeNitH-BE) must produce exactly the same numbers and bytes.
2. **ml-worker.** A local service that serves embeddings and retrieval-augmented search over the owner's own notes for the zeNitH assistant.
3. **Evaluation.** A harness that measures retrieval and answer quality, with ablations and a long-context baseline.

## Contents

- [Features](#features)
- [Getting started](#getting-started)
- [Reference oracle and data contract](#reference-oracle-and-data-contract)
- [ml-worker](#ml-worker)
- [RAG indexing](#rag-indexing)
- [RAG search](#rag-search)
- [RAG evaluation](#rag-evaluation)
- [Privacy](#privacy)
- [Testing and CI](#testing-and-ci)
- [Roadmap](#roadmap)
- [License](#license)

## Features

- **Oracle:** pure `replay(events) -> State` with `Decimal` arithmetic, hashing v1 and v2, Merkle roots and proofs.
- **Data contract generators:** replay fixtures, hashing test vectors, analytics fixtures, and a synthetic demo dataset, all reproducible from fixed seeds.
- **Embedding API:** `BAAI/bge-m3` (1024 dimensions, normalized) on CPU, pinned model revision, loopback only.
- **Hybrid RAG search:** pgvector cosine search plus BM25 (`pg_search`), fused with Reciprocal Rank Fusion, reranked by a `BAAI/bge-reranker-v2-m3` cross-encoder, and orchestrated by a LangGraph agent that rewrites the query when results are weak.
- **Anti-lookahead:** every search takes an `as_of` time and never returns a note written after it.
- **Idempotent indexer:** markdown with front matter, heading-aware chunking, optional LLM context prefixes, one document per transaction, advisory lock.
- **Evaluation harness:** recall@5, MRR@10, hit@1, status accuracy, latency, per-category recall, cross-validated threshold curves, seven retrieval ablations, and RAG versus long-context answers graded by an LLM judge.
- **Hardened API:** request size limits, strict validation, sanitized error messages, and no query text in traces.

## Getting started

### Prerequisites
- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- For ml-worker: about 4.6 GB of disk for the model download, and PostgreSQL with the zeNitH migrations

### Install and test

```sh
uv sync                    # oracle and tests
uv sync --extra worker     # adds ml-worker dependencies
uv run pytest
```

## Reference oracle and data contract

`src/crypto_analyzer/oracle/` contains:

| Module | Purpose |
|---|---|
| `ledger.py` | bookkeeping rules and replay |
| `hashing.py` | canonical payload, leaf and chain hashes, Merkle tree |
| `fixtures.py` | replay cases: valid histories with expected results, and histories that must be rejected |
| `vectors.py` | hashing test vectors: payloads, leaves, chains, roots, proofs |
| `analytics_fixtures.py` | expected risk and return statistics |
| `demo_fixture.py` | synthetic dataset for demo mode |

Regenerate the data contract into a `zeNitH-BE` clone next to this repository:

```sh
uv run python -m crypto_analyzer.oracle.fixtures ../zeNitH-BE/spec/fixtures/ledger-v2.json 2
uv run python -m crypto_analyzer.oracle.vectors ../zeNitH-BE/spec/test-vectors/stream0-v1.json
```

All numbers in fixtures and vectors are made up from fixed seeds, so the files can be regenerated identically.

## ml-worker

```sh
uv run ml-worker
```

| Endpoint | Description |
|---|---|
| `GET /health` | `{status, model, dimension, rag_search}`; answers once the embedding model and reranker are loaded |
| `POST /embed` | `{"texts": [...]}` → `{model, dimension, embeddings}` |
| `POST /rag/search` | passage search for the assistant |

Limits: up to 64 texts per request and 8000 characters per text; empty texts, NUL characters, and lone surrogates are rejected with 422; bodies over 4 MiB with 413; a model that fails to return valid vectors answers 503.

Settings: `ML_WORKER_HOST`, `ML_WORKER_PORT` (default 8765), `ML_WORKER_MODEL_NAME`, `ML_WORKER_MODEL_REVISION`, `ML_WORKER_BATCH_SIZE`, `ML_WORKER_MAX_SEQUENCE_TOKENS` (default 1024), `ML_WORKER_MAX_TEXTS`, `ML_WORKER_MAX_CHARACTERS`, `ML_WORKER_MAX_BODY_BYTES` (default 4194304).

### Docker

The `Dockerfile` builds a CPU-only image (non-root user, model cache on the `/models` volume). The `image` workflow publishes `ghcr.io/<owner>/zenith-ml:<tag>` for every `v*` tag. Compose for running it lives in `zeNitH-BE` (`infra/compose.yaml`, profile `ml`).

## RAG indexing

`ml-worker-index` reads every `.md` file in the knowledge folder (default `/knowledge`; dot files and symlinks are skipped) and writes `rag_documents` and `rag_chunks`. Each file starts with front matter:

```yaml
---
title: Document title
doc_type: thesis | journal | philosophy | research | ai_analysis
asset: SYMBOL          # optional
written_at: 2026-03-01 # or 2026-03-01T09:30:00+07:00
---
```

A date without a time is read as the end of that day in UTC+7.

Pipeline: split by markdown heading, then into chunks of about 1600 characters; optionally generate a `context_prefix` per chunk with Gemini; embed `context_prefix + chunk` with BGE-M3; store one document per transaction. Unchanged documents are skipped, missing files are removed, and every change bumps `rag_index_state.version` so the assistant's answer cache is invalidated.

```sh
uv run ml-worker-index --dry-run
uv run ml-worker-index
```

Exit codes: `0` success, `1` some documents failed (the rest are stored), `2` run stopped (configuration, connection, lock, rejected API key, or daily quota).

## RAG search

```json
{"query": "what does the halving mean for bitcoin?", "as_of": "2026-12-11T00:00:00+07:00",
 "doc_types": ["thesis"], "asset": "BTC", "top_k": 5}
```

1. **Exact cache**, keyed by the normalized query, filters, `top_k`, index version, and the set of documents visible at `as_of`. Only `ok` results are cached.
2. **Retrieve and rerank:** pgvector and BM25 candidates, RRF fusion, cross-encoder scores from 0 to 1.
3. **Retry:** if no chunk passes `RAG_SCORE_THRESHOLD`, the query is rewritten and searched again, up to 3 attempts. `as_of` is never relaxed.
4. **Insufficient:** the response returns `status: insufficient`, a suggestion of what kind of note is missing, and the single closest chunk, still within `as_of`.

Every search is recorded in `rag_traces` (status, attempts, scores, stage durations) without the query text, and traces expire after `RAG_TRACE_RETENTION_DAYS`.

## RAG evaluation

The `rag-eval` command runs on its own two databases (with and without context prefixes), so the real index is never touched. The corpus and questions are JSONL files kept outside the repository.

```sh
uv run rag-eval check  --corpus <corpus.jsonl> --questions <questions.jsonl>
uv run rag-eval index  --corpus <corpus.jsonl> --questions <questions.jsonl>
uv run rag-eval run    --corpus <corpus.jsonl> --questions <questions.jsonl> --out eval-output/<name>
uv run rag-eval answer --corpus <corpus.jsonl> --questions <questions.jsonl> --run eval-output/<name>
uv run rag-eval report --corpus <corpus.jsonl> --questions <questions.jsonl> --run eval-output/<name>
```

- **Variants:** A (production agent), B (single attempt), C (no reranker), D (no full-text), E (no semantic search), F (no context prefix), G (`tsvector` full-text as a BM25 baseline).
- **Answers:** RAG answers versus long-context answers over the whole visible corpus, graded by a judge model. The `answer` step resumes after an interruption such as a daily quota stop.
- **Report:** `summary.json` and `report.md` with recall@5, MRR@10, hit@1, status accuracy, `as_of` violations (must be 0), p50/p95 latency, per-category recall, a 5-fold cross-validated threshold curve, and the answer comparison.

## Privacy

- No real portfolio data is stored in this repository. Fixtures and vectors use made-up numbers, and `.gitignore` blocks portfolio files, backups, reports, logs, and notebooks as a second fence.
- Text goes to Gemini only when `RAG_DATABASE_CLASS=demo`, `RAG_LLM_BILLING_TIER=paid`, or the explicit opt-in `RAG_ALLOW_FREE_TIER_ON_REAL=true` is set. By default, the real ledger is indexed and searched entirely on the local machine.
- With the free-tier opt-in, knowledge documents and queries are sent to the Gemini free tier, where they may be reviewed and used for training. A warning is logged every time it is enabled. Do not write real position amounts in the knowledge folder.
- ml-worker listens on loopback only.

## Testing and CI

```sh
uv run pytest
```

CI checks out `zeNitH-BE` next to this repository, starts PostgreSQL with pgvector and `pg_search`, and runs the full suite with `REQUIRE_DB=1`. Security and abuse cases live in dedicated `*_security.py` files.

## Roadmap

- Scheduled risk models: volatility baselines (EWMA, GARCH, HAR), calibrated VaR with Kupiec and Christoffersen tests, market regimes (HMM), and anomaly detection. Deep learning models ship only if they beat the baselines statistically.
- Forecasts written to PostgreSQL and anchored on-chain before their validity window starts.
- Research: pre-registered experiments and RLVR with the deterministic ledger as the verifier.

## License

Released under the [MIT License](LICENSE).
