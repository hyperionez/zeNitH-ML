# zeNitH-ML

Sisi Python dari **zeNitH**, ledger portofolio crypto yang riwayatnya bisa dibuktikan tidak pernah diubah. Gambaran app lengkap, aturan pembukuan, dan aturan hashing ada di README `zeNitH-BE`.

## Peran repo ini

1. **Oracle (implementasi acuan).** `crypto_analyzer/oracle/` berisi versi Python dari aturan pembukuan (`ledger.py`, fungsi murni `replay(events) -> State` dengan `Decimal`) dan hashing v1 (`hashing.py`). Backend Rust di `zeNitH-BE` harus menghasilkan angka dan byte yang sama persis dengan oracle ini.
2. **Generator kontrak data.** Oracle menghasilkan file yang dipakai semua implementasi:
   - `fixtures.py`: kasus replay (riwayat sah beserta hasil yang diharapkan, dan riwayat yang wajib ditolak).
   - `vectors.py`: test vector hashing (payload, leaf, chain, root Merkle, bukti).
3. **ml-worker.** Layanan Python di Docker (`src/ml_worker/`). Saat ini berisi endpoint embedding untuk pencarian catatan; model risiko terjadwal (volatilitas, VaR terkalibrasi, regime, anomali) menyusul. Hasil model ditulis ke Postgres; aplikasi Rust hanya membacanya.
4. **Lab riset.** Eksperimen yang protokolnya di-anchor lebih dulu, dan riset RLVR dengan ledger deterministik sebagai verifier.

## Menjalankan

```
uv sync
uv run pytest
```

Membuat ulang kontrak data ke repo `zeNitH-BE` yang ada di sebelah repo ini:

```
uv run python -m crypto_analyzer.oracle.fixtures ../zeNitH-BE/spec/fixtures/ledger-v2.json 2
uv run python -m crypto_analyzer.oracle.vectors ../zeNitH-BE/spec/test-vectors/stream0-v1.json
```

Semua angka di fixture dan test vector adalah angka karangan yang dibuat dari seed tetap, sehingga file bisa dibuat ulang persis sama.

## ml-worker

Model embedding `BAAI/bge-m3` (1024 dimensi, vektor dinormalisasi) berjalan di CPU dengan revisi model yang dipin. Endpoint hanya untuk `127.0.0.1`:

- `GET /health`: `{status, model, dimension, rag_search}`, menjawab setelah model embedding dan reranker selesai dimuat.
- `POST /embed`: `{"texts": [...]}` → `{model, dimension, embeddings}`. Teks kosong, lebih dari 64 teks, teks lebih dari 8000 karakter, atau teks berisi NUL atau surrogate UTF-16 ditolak dengan 422; body lebih dari 4 MiB ditolak dengan 413; model yang gagal menghasilkan vektor valid dijawab 503.
- `POST /rag/search`: pencarian catatan untuk asisten (lihat bagian Query RAG).

Menjalankan lokal (unduhan model pertama sekitar 4,6 GB ke cache Hugging Face: BGE-M3 dan reranker):

```
uv sync --extra worker
uv run ml-worker
```

Pengaturan lewat environment: `ML_WORKER_HOST`, `ML_WORKER_PORT` (default 8765), `ML_WORKER_MODEL_NAME`, `ML_WORKER_MODEL_REVISION`, `ML_WORKER_BATCH_SIZE`, `ML_WORKER_MAX_SEQUENCE_TOKENS` (default 1024), `ML_WORKER_MAX_TEXTS`, `ML_WORKER_MAX_CHARACTERS`, `ML_WORKER_MAX_BODY_BYTES` (default 4194304).

Image Docker dibangun dari `Dockerfile` (torch versi CPU, user non-root, cache model di volume `/models`) dan dipublikasikan ke `ghcr.io/<owner>/zenith-ml:<tag>` oleh workflow `image` setiap tag `v*`. Compose untuk menjalankannya ada di repo `zeNitH-BE` (`infra/compose.yaml`, profil `ml`).

### Indexing RAG

`ml-worker-index` membaca semua file `.md` di folder pengetahuan (default `/knowledge`, folder dan file yang diawali titik dilewati, symlink tidak diikuti) lalu menulis ke tabel `rag_documents` dan `rag_chunks` (migration `0012_rag` di `zeNitH-BE`). Setiap file diawali front matter:

```
---
title: Judul dokumen
doc_type: thesis | journal | philosophy | research | ai_analysis
asset: SIMBOL (opsional)
written_at: 2026-03-01 atau 2026-03-01T09:30:00+07:00
---
```

Tanggal tanpa jam dibaca sebagai akhir hari itu di UTC+7, supaya filter anti-lookahead tidak memakai dokumen sebelum hari itu selesai.

Alurnya: potong per heading markdown lalu per sekitar 1600 karakter (`langchain-text-splitters`), buat `context_prefix` per chunk dengan Gemini bila diizinkan, embed `context_prefix + chunk` dengan BGE-M3, lalu simpan satu dokumen per transaksi. Dokumen dengan hash isi dan konfigurasi pipeline yang sama dilewati; file yang hilang dihapus dari index; setiap perubahan menaikkan `rag_index_state.version`. Run yang terputus cukup dijalankan ulang. Folder kosong tidak menghapus index kecuali dengan `--allow-empty`, dan hanya satu run yang boleh berjalan dalam satu waktu (advisory lock).

`context_prefix` dikirim ke Gemini hanya bila `RAG_DATABASE_CLASS=demo`, `RAG_LLM_BILLING_TIER=paid`, atau `RAG_ALLOW_FREE_TIER_ON_REAL=true`, dan `GEMINI_API_KEY` terisi. Ledger asli dengan free tier (default) tetap diindeks tanpa prefix, tanpa ada data yang keluar dari laptop. `RAG_ALLOW_FREE_TIER_ON_REAL=true` adalah izin sadar dari pemilik: dokumen pengetahuan dan query ikut terkirim ke Gemini free tier, yang boleh ditinjau manusia dan dipakai Google untuk melatih model. Setiap kali Gemini dinyalakan dengan izin ini, log menulis satu peringatan. Jangan tulis nominal posisi asli di `knowledge/`, karena tidak ada penyaring angka sebelum teks dikirim.

```
uv run ml-worker-index --dry-run
uv run ml-worker-index
docker compose -f infra/compose.yaml --env-file infra/.env --profile ml run --rm ml-worker /app/.venv/bin/python -m ml_worker.rag
```

Kode keluar: 0 berhasil, 1 ada dokumen yang gagal dibaca atau diproses (dokumen lain tetap tersimpan), 2 run dihentikan (konfigurasi, koneksi, lock, kunci API ditolak, kuota harian habis).

Pengaturan: koneksi database lewat `ML_DATABASE_URL` atau variabel libpq (`PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD`, `PGDATABASE`); `RAG_KNOWLEDGE_DIR`, `GEMINI_API_KEY`, `GEMINI_BASE_URL`, `RAG_CONTEXT_MODEL` (default `gemini-3.5-flash-lite`), `RAG_LLM_BILLING_TIER` (`free`/`paid`), `RAG_DATABASE_CLASS` (`real`/`demo`), `RAG_ALLOW_FREE_TIER_ON_REAL` (`true`/`false`, default `false`; nilai lain menghentikan startup), `RAG_CHUNK_CHARACTERS` (default 1600, maksimal 4000), `RAG_CHUNK_OVERLAP` (default 200), `RAG_MAX_DOCUMENT_BYTES` (default 400000), `RAG_LLM_REQUESTS_PER_MINUTE` (default 10), `RAG_LLM_MAX_RETRIES` (default 2).

### Query RAG

`POST /rag/search` mencari potongan catatan yang relevan untuk satu pertanyaan. Endpoint ini hanya mengembalikan potongan; jawaban akhir beserta sitasinya ditulis asisten di aplikasi.

```json
{"query": "apa dampak halving bitcoin?", "as_of": "2026-12-11T00:00:00+07:00",
 "doc_types": ["thesis"], "asset": "BTC", "top_k": 5}
```

`query` 1–500 karakter, `as_of` wajib dan memakai zona waktu, `doc_types` opsional (`thesis`, `journal`, `philosophy`, `research`, `ai_analysis`), `asset` opsional, `top_k` 1–10 (default 5). Hanya dokumen dengan `written_at <= as_of` yang dipakai, jadi pertanyaan tentang masa lalu tidak melihat catatan yang ditulis sesudahnya.

Alurnya:

1. Cache persis: kunci dari pertanyaan yang dinormalisasi, filter, `top_k`, versi index, dan himpunan dokumen yang terlihat pada `as_of`. Hanya hasil `ok` yang disimpan; entri dari versi index lama dihapus.
2. Bila tidak ada di cache, graph LangGraph berjalan: embed pertanyaan dengan BGE-M3, ambil kandidat dari pgvector (cosine) dan BM25 (`pg_search`), gabungkan dengan RRF, lalu nilai ulang terhadap pertanyaan asli dengan cross-encoder `BAAI/bge-reranker-v2-m3` (skor 0–1).
3. Hasil cukup bila minimal 1 potongan berskor ≥ `RAG_SCORE_THRESHOLD`. Bila kurang, query ditulis ulang dan dicari lagi, maksimal 3 percobaan. Penulisan ulang memakai Gemini dengan aturan privasi yang sama seperti `context_prefix`; bila Gemini tidak diizinkan, tidak ada kunci, atau gagal, percobaan berikutnya melepas filter `doc_types`/`asset` dan mengambil kandidat lebih banyak. `as_of` tidak pernah dilonggarkan.
4. Bila tetap kurang, status `insufficient` dengan `suggestion` (topik, jenis dokumen, aset, dan batas tanggal dokumen yang dibutuhkan) dan satu potongan berskor tertinggi dari semua percobaan, walau di bawah ambang. Potongan ini tetap mematuhi `as_of`. Hasil `insufficient` tidak masuk cache.

Respons: `{status, cached, index_version, attempts, queries, chunks: [{chunk_id, doc_id, title, source_path, doc_type, asset, written_at, section, content, score}], best_score, suggestion}`. Database atau model yang tidak siap menghasilkan 503.

Setiap pencarian dicatat di tabel `rag_traces` (status, jumlah percobaan, mode penulisan ulang, skor tertinggi, durasi per tahap) tanpa teks pertanyaan, dan dihapus setelah `RAG_TRACE_RETENTION_DAYS` hari. Tidak ada trace yang dikirim ke layanan luar.

Pengaturan: `RAG_RERANKER_MODEL`, `RAG_RERANKER_REVISION`, `RAG_RERANK_MAX_TOKENS` (default 512), `RAG_RERANK_BATCH_SIZE` (default 8), `RAG_CANDIDATES` (default 20), `RAG_WIDENED_CANDIDATES` (default 40, maksimal 100), `RAG_SCORE_THRESHOLD` (default 0.3, dikalibrasi ulang pada set evaluasi), `RAG_RRF_K` (default 60), `RAG_REWRITE_MODEL` (default `gemini-3.5-flash-lite`), `RAG_REWRITE_MAX_RETRIES` (default 1), `RAG_TRACE_RETENTION_DAYS` (default 90), ditambah pengaturan database, Gemini, `RAG_LLM_BILLING_TIER`, `RAG_DATABASE_CLASS` dan `RAG_ALLOW_FREE_TIER_ON_REAL` yang sama dengan indexing. Migration `0013_rag_query` di `zeNitH-BE` dan `infra/ml-grants.sql` harus sudah diterapkan.

### Evaluasi RAG

`python -m rag_eval` (atau `rag-eval`) mengukur kualitas pencarian dan jawaban pada korpus evaluasi, terpisah dari index sungguhan. Korpus dan pertanyaan disimpan sebagai JSONL di luar repo dan diberikan lewat `--corpus` dan `--questions`:

- Korpus, satu dokumen per baris: `source_path` (path relatif berakhiran `.md`), `title`, `doc_type`, `asset` (opsional), `written_at`, `body`, `sources` (URL rujukan).
- Pertanyaan, satu per baris: `id`, `question`, `as_of`, `doc_types` dan `asset` (opsional), `category` (`single_fact`, `multi_document`, `paraphrase`, `exact_term`, `time_bound`, `unanswerable`), `evidence` (daftar `source_path` + `quote`), `reference_answer`. Pertanyaan `unanswerable` tidak punya bukti; pertanyaan lain wajib punya. Sebuah potongan dihitung relevan bila memuat kutipan bukti, sehingga label tetap berlaku walau ukuran chunk diubah.

Evaluasi memakai dua database sendiri (`infra/rag-eval.sql` di `zeNitH-BE`, lalu `ledger-migrate` ke keduanya): `RAG_EVAL_PREFIX_URL` untuk index dengan `context_prefix` dan `RAG_EVAL_PLAIN_URL` untuk index tanpa prefix. Index, cache, dan trace sungguhan tidak disentuh.

```
uv sync --extra worker
uv run rag-eval check --corpus <corpus.jsonl> --questions <questions.jsonl>
uv run rag-eval index --corpus <corpus.jsonl> --questions <questions.jsonl>
uv run rag-eval run --corpus <corpus.jsonl> --questions <questions.jsonl> --out eval-output/<nama>
uv run rag-eval answer --corpus <corpus.jsonl> --questions <questions.jsonl> --run eval-output/<nama>
uv run rag-eval report --corpus <corpus.jsonl> --questions <questions.jsonl> --run eval-output/<nama>
```

- `check` memvalidasi korpus dan pertanyaan: kutipan harus ada di dokumennya, dokumen bukti tidak boleh ditulis setelah `as_of` dan harus lolos filter pertanyaan.
- `index` mengindeks korpus ke kedua database dengan pipeline indexing yang sama, lalu memeriksa bahwa setiap kutipan bukti utuh di salah satu potongan. Index prefix butuh Gemini, jadi butuh `RAG_DATABASE_CLASS=demo`, `RAG_LLM_BILLING_TIER=paid`, atau `RAG_ALLOW_FREE_TIER_ON_REAL=true`.
- `run` menjalankan setiap pertanyaan pada varian A (produksi, dengan agen), B (satu percobaan), C (tanpa reranker), D (tanpa full-text), E (tanpa semantik), F (tanpa prefix), dan G (full-text `tsvector` sebagai pembanding BM25). `--variants` memilih sebagian.
- `answer` membuat jawaban dari potongan varian A dan dari seluruh korpus yang terlihat pada `as_of` (long context), lalu menilainya dengan model juri (`RAG_EVAL_ANSWER_MODEL`, default `gemini-3.5-flash-lite`; `RAG_EVAL_JUDGE_MODEL`, default `gemini-3.5-flash`; `RAG_EVAL_REQUESTS_PER_MINUTE`, default 4). Aturan privasi yang sama berlaku. Bila `answers.jsonl` sudah ada (misalnya run berhenti karena kuota harian habis), perintah yang sama melanjutkan: baris yang berhasil disimpan, baris yang gagal dan pertanyaan yang belum dijawab dikerjakan lagi. Melanjutkan ditolak bila model atau versi prompt berbeda dari run sebelumnya.
- `report` menulis `summary.json` dan `report.md`: recall@5, MRR@10, hit@1, ketepatan status `ok`/`insufficient`, jumlah potongan yang melanggar `as_of` (harus 0), latensi p50/p95, recall per kategori, kurva ambang reranker dengan validasi silang 5-fold, dan perbandingan jawaban RAG dengan long context.

Hasil ditulis ke folder `--out`; `eval-output/` diabaikan git.

## Data

Repo ini tidak menyimpan data portofolio asli dalam bentuk apa pun. Data asli tinggal di luar repo; `.gitignore` menolak file portofolio, backup, laporan, log, dan notebook sebagai pagar kedua.

## Lisensi

MIT
