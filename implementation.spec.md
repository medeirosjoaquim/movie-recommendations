# Implementation Spec: Find Me a Movie I Can Actually Watch Tonight

Phased implementation plan derived from `spec.md`. Each phase is independently testable.

---

## Phase 1: Dataset Pipeline (scripts 01-03)

**Goal**: Raw CSV -> clean Parquet with `row_id`, `search_text`, and typed columns.

### 1a. Download + Inspect
- `scripts/01_download_dataset.py` — kagglehub download, copy largest CSV to `data/raw/`
- `scripts/02_inspect_dataset.py` — load sample, print columns/dtypes/nulls, write `data/processed/schema_report.md`
- **Verify**: `schema_report.md` exists, CSV in `data/raw/`

### 1b. Data Preparation
- `scripts/03_prepare_movies.py` — load raw CSV, normalize columns, apply COLUMN_ALIASES, drop adult/unreleased, parse dates, create `row_id`, build `search_text` via `app/text_builder.py`
- `app/text_builder.py` — `safe_str()` + `build_movie_search_text()` from spec section 10
- **Verify**: `data/processed/movies.parquet` exists with `row_id`, `search_text`, `release_year` columns
- **Test**: `tests/test_text_builder.py` — missing fields, no "nan" output, includes title/overview/genres

### Key decisions
- Column detection must be dynamic (spec section 3). Use `COLUMN_ALIASES` but skip missing columns gracefully.
- Quality filters (vote_count >= 50, etc.) applied at search time, NOT during prep (spec section 10 guidance).
- Only destructive prep drops: adult=True rows, status != "Released", missing title.

---

## Phase 2: Embedding + Index Pipeline (scripts 04-05)

**Goal**: Parquet -> normalized embeddings .npy -> 2-bit and 4-bit Turbovec indexes.

### 2a. Embedding Generation
- `scripts/04_build_embeddings.py` — load Parquet, encode `search_text` with Sentence Transformers, batch encode with `normalize_embeddings=True`, save `.npy` + metadata Parquet
- `app/embeddings.py` — shared embedding logic (model loading, encode function)
- CLI args: `--limit`, `--batch-size` (default 512), `--model-name` (default `all-MiniLM-L6-v2`)
- **Verify**: `data/processed/movie_embeddings.npy` shape matches metadata row count, dtype float32
- Model: `all-MiniLM-L6-v2` (384-dim). Alternative: `BAAI/bge-small-en-v1.5`.

### 2b. Turbovec Index Build
- `scripts/05_build_turbovec_index.py` — load embeddings + metadata, create `IdMapIndex` for both 2-bit and 4-bit, use `row_id` as uint64 IDs, write `.tvim` files
- `app/index_store.py` — shared index loading/writing logic
- **Verify**: `data/indexes/movies_4bit.tvim` and `movies_2bit.tvim` exist, file sizes reasonable (~dim * n_vectors * bits / 8)

### Key decisions
- Turbovec `IdMapIndex` with `add_with_ids(embeddings, ids)` where ids are uint64 `row_id` values.
- Index files use `.tvim` extension (IdMap format).
- Allowlist search: `index.search(query_embedding, k=50, allowlist=allowed_ids)` returns `min(k, len(allowed))` results.

---

## Phase 3: Search Engine Core (app modules)

**Goal**: Natural language query -> parsed filters -> allowlist -> Turbovec search -> reranked results with explanations.

### 3a. Filters
- `app/filters.py` — `build_allowlist(df, filters) -> np.ndarray[uint64]` from spec section 15
- `app/schemas.py` — Pydantic/dataclass definitions for SearchRequest, SearchResult, SearchResponse (spec section 14)
- **Test**: `tests/test_filters.py` — runtime, year, adult, language, missing columns

### 3b. Query Parser
- `app/query_parser.py` — `parse_query_filters(query: str) -> dict` from spec section 16
- Pattern-based: regex for runtime/year, keyword matching for genre exclusions, term exclusions
- Merges inferred filters with explicit UI filters (inference wins for specific constraints)

### 3c. Ranking + Explanations
- `app/ranking.py` — `rerank_results(results, query)` from spec section 17, `explain_match(movie, query, filters)` from spec section 18
- Adjusts semantic score based on: rating, vote count, runtime preference, obscurity preference
- Lightweight explanation: rule-based, no LLM

### 3d. Search Engine
- `app/search.py` — `MovieSearchEngine` class (spec section 14)
  - `__init__`: loads model, metadata Parquet, both Turbovec indexes (lazy or eager)
  - `search(request: SearchRequest) -> SearchResponse`: parse query -> embed -> build allowlist -> Turbovec search -> fetch metadata -> rerank -> explain -> return
  - Timing instrumentation for every stage
- **Test**: `tests/test_search_contract.py` — construct SearchRequest, verify SearchResponse shape, at most k results

---

## Phase 4: Streamlit UI

**Goal**: Working search app with sidebar filters, result cards, example queries.

- `app/ui_streamlit.py` (spec section 19)
  - Page title + search input
  - Sidebar: min/max year, max runtime, min rating, min vote count, language, adult toggle, bit width, result count
  - Result cards: title, year, runtime, rating, vote count, genres, overview, scores, "why" explanation
  - Example query buttons
  - Inferred filters display
  - Search timing breakdown
  - "Blog mode" expander with raw JSON
  - Loading messages, empty state message
- Run: `streamlit run app/ui_streamlit.py`
- **Verify**: Manual — search "tense but not depressing, under 100 minutes, after 2010" returns relevant results

---

## Phase 5: Benchmark + Blog Data (script 06)

**Goal**: Quantitative comparison for blog post.

- `scripts/06_benchmark_search.py` (spec section 21)
  - 10 test queries
  - Compare: 4-bit no filters, 4-bit with filters, 2-bit with filters, keyword baseline
  - Optional: brute-force cosine on 50k sample
  - Metrics: latency, candidate count, top 10 titles, index size, memory
  - Output: `blog/benchmark_results.md` + `data/processed/benchmark_results.json`

---

## Phase 6: Polish + Tests

**Goal**: Production-quality, documented, testable.

- Tests (spec section 22):
  - `tests/test_text_builder.py` — missing fields, no "nan", includes expected fields
  - `tests/test_filters.py` — runtime, year, adult, language, missing columns
  - `tests/test_search_contract.py` — dataclass construction, response shape, k limit
- `app/dataset.py` — shared dataset loading utility
- `README.md` — setup, pipeline commands, architecture overview
- `blog/outline.md` + `blog/notes.md` — blog post scaffolding

---

## Phase 7: Optional FastAPI API

**Goal**: REST API wrapping the same MovieSearchEngine. Only after Phase 4 works.

- `app/api.py` (spec section 20)
  - `GET /health`
  - `POST /search` — accepts SearchRequest JSON, returns SearchResponse JSON
  - `GET /movies/{row_id}` — single movie lookup
- Run: `uvicorn app.api:app`
- Shares `MovieSearchEngine` with Streamlit — no duplicated logic

---

## Phase 8: Full Pipeline Run + Blog Capture

**Goal**: End-to-end on full dataset, capture results.

1. Small run (10k movies) — validate pipeline
2. Medium run (200k movies) — benchmark + blog data
3. Full run (attempt ~930k if RAM allows)
- Capture benchmark results to `blog/benchmark_results.md`
- Write blog notes

---

## Dependency Notes

- **turbovec 0.5.2** — Python bindings for Rust index. Key API:
  - `IdMapIndex(dim=384, bit_width=4)` — creates index matching embedding dimension
  - `index.add_with_ids(embeddings, ids)` — ids must be `np.uint64`
  - `scores, ids = index.search(query_emb, k=50, allowlist=allowed_ids)` — allowlist is `np.ndarray[uint64]`
  - `index.write("path.tvim")` / `IdMapIndex.load("path.tvim")` — persistence
  - Output length is `min(k, len(allowlist))` — handles small candidate sets natively
  - No codebook training needed — add vectors, they're indexed

- **sentence-transformers** — `SentenceTransformer(model_name)`, `model.encode(texts, batch_size=N, normalize_embeddings=True)` returns numpy arrays

- **Embedding dimension**: `all-MiniLM-L6-v2` outputs 384-dim vectors. This must match `IdMapIndex(dim=384, ...)`

- **Streamlit** — `streamlit run app/ui_streamlit.py`, uses `st.cache_resource` for model/index loading

## File Dependency Graph

```
Phase 1: scripts/01 -> scripts/02 -> scripts/03 + app/text_builder.py
Phase 2: Phase 1 -> scripts/04 + app/embeddings.py -> scripts/05 + app/index_store.py
Phase 3: Phase 2 -> app/schemas.py, app/filters.py, app/query_parser.py, app/ranking.py, app/search.py
Phase 4: Phase 3 -> app/ui_streamlit.py
Phase 5: Phase 4 -> scripts/06_benchmark_search.py
Phase 6: All phases -> tests/, README.md
Phase 7: Phase 4 -> app/api.py
Phase 8: All phases -> blog/
```

## Quick Start (after Phase 1-3 implemented)

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

python scripts/01_download_dataset.py
python scripts/02_inspect_dataset.py
python scripts/03_prepare_movies.py --limit 10000
python scripts/04_build_embeddings.py --limit 10000 --batch-size 512
python scripts/05_build_turbovec_index.py
streamlit run app/ui_streamlit.py
```
