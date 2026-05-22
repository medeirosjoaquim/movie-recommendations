# Project Spec: Find Me a Movie I Can Actually Watch Tonight

Build a local semantic movie-search app using the Kaggle TMDB movies dataset, Sentence Transformers embeddings, and Turbovec compressed vector search.

The app should let a user search by mood, vibe, and practical constraints like:

- "I want something tense but not depressing, under 100 minutes, after 2010"
- "80s action energy but modern"
- "beautiful, slow, weird, but not too obscure"
- "funny thriller with no superheroes"
- "short emotional indie movie I can finish tonight"
- "sci-fi but more philosophical than action"

The goal is to reduce decision fatigue, not just build another movie recommender.

---

## 1. Project Name

**Find Me a Movie I Can Actually Watch Tonight**

Alternative names:

- Movie Tonight
- Watchable Tonight
- VibeFlix
- Mood Movie Search
- Decision Fatigue Movie Finder

---

## 2. Core Idea

Most movie search is keyword-first. Real movie choice is mood-first and constraint-heavy.

A user does not usually think:

> genre = thriller, year > 2010, runtime < 100

They think:

> I want something tense but not depressing, and I do not want a 3-hour movie.

This app should combine:

1. Semantic search over movie text.
2. Hard metadata filters.
3. Lightweight query parsing for constraints.
4. Turbovec compressed vector search.
5. A simple UI.
6. Benchmark results suitable for a blog post.

---

## 3. Dataset

Use this Kaggle dataset:

- Dataset slug: `asaniczka/tmdb-movies-dataset-2023-930k-movies`
- Kaggle page: https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies

Download using `kagglehub`:

```python
import kagglehub

path = kagglehub.dataset_download("asaniczka/tmdb-movies-dataset-2023-930k-movies")

print("Path to dataset files:", path)

Docs:

KaggleHub GitHub: https://github.com/Kaggle/kagglehub
Kaggle API docs: https://www.kaggle.com/docs/api
Turbovec GitHub: https://github.com/RyanCodrai/turbovec
Turbovec PyPI: https://pypi.org/project/turbovec/
Sentence Transformers docs: https://www.sbert.net/
Streamlit docs: https://docs.streamlit.io/
FastAPI docs: https://fastapi.tiangolo.com/

Important:

The dataset schema may change. The implementation must inspect columns dynamically and avoid assuming every field exists.

Expected useful columns may include:

id
title
original_title
overview
tagline
genres
keywords
release_date
runtime
vote_average
vote_count
popularity
original_language
spoken_languages
adult
status
poster_path
backdrop_path
homepage
imdb_id
4. Technical Stack

Use Python.

Required:

Python 3.11+
kagglehub
pandas
numpy
pyarrow
sentence-transformers
turbovec
streamlit
pydantic
rich
tqdm

Optional:

fastapi
uvicorn
duckdb
polars
orjson
pytest
ruff
5. Repository Structure

Create this structure:

movie-tonight/
  README.md
  pyproject.toml
  .env.example
  .gitignore

  data/
    raw/
    processed/
    indexes/

  scripts/
    01_download_dataset.py
    02_inspect_dataset.py
    03_prepare_movies.py
    04_build_embeddings.py
    05_build_turbovec_index.py
    06_benchmark_search.py

  app/
    __init__.py
    config.py
    schemas.py
    dataset.py
    text_builder.py
    filters.py
    query_parser.py
    embeddings.py
    index_store.py
    search.py
    ranking.py
    ui_streamlit.py

  tests/
    test_filters.py
    test_text_builder.py
    test_search_contract.py

  blog/
    outline.md
    notes.md
    benchmark_results.md
6. Install

Use uv if available.

Create pyproject.toml:

[project]
name = "movie-tonight"
version = "0.1.0"
description = "Semantic movie search using Kaggle TMDB, Sentence Transformers, and Turbovec"
requires-python = ">=3.11"
dependencies = [
  "kagglehub",
  "pandas",
  "numpy",
  "pyarrow",
  "sentence-transformers",
  "turbovec",
  "streamlit",
  "pydantic",
  "rich",
  "tqdm",
  "duckdb",
  "orjson",
]

[project.optional-dependencies]
dev = [
  "pytest",
  "ruff",
]

[tool.ruff]
line-length = 100

Install:

uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"

Alternative:

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
7. Implementation Order

Follow this exact order:

Create project structure.
Create pyproject.toml.
Implement dataset download.
Implement dataset inspection.
Implement data preparation with robust column handling.
Implement text builder.
Implement embedding generation.
Implement Turbovec index builder.
Implement filters.
Implement query parser.
Implement search engine.
Implement Streamlit UI.
Add benchmark script.
Add tests.
Add README.
Run the full pipeline on a small limit first.
Run the full pipeline on the largest feasible dataset size.
Capture benchmark results for blog post.
8. Dataset Download Script

Create scripts/01_download_dataset.py.

Requirements:

Download the dataset using kagglehub.dataset_download.
Copy or reference the downloaded CSV into data/raw.
Print discovered files.
Do not hardcode the exact CSV filename.
If multiple CSV files exist, choose the largest CSV by file size as the likely movie dataset.

Implementation:

from pathlib import Path
import shutil
import kagglehub

DATASET = "asaniczka/tmdb-movies-dataset-2023-930k-movies"

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

path = Path(kagglehub.dataset_download(DATASET))
print(f"Downloaded dataset path: {path}")

csv_files = list(path.rglob("*.csv"))
if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {path}")

csv_files = sorted(csv_files, key=lambda p: p.stat().st_size, reverse=True)
source_csv = csv_files[0]

target_csv = RAW_DIR / source_csv.name
if not target_csv.exists():
    shutil.copy2(source_csv, target_csv)

print(f"Using CSV: {target_csv}")
print("All discovered CSV files:")

for file in csv_files:
    size_mb = file.stat().st_size / 1024 / 1024
    print(f"- {file} ({size_mb:.2f} MB)")
9. Dataset Inspection Script

Create scripts/02_inspect_dataset.py.

Requirements:

Load a small sample first.
Print columns.
Print dtypes.
Print null percentages.
Print sample rows.
Save a schema report to data/processed/schema_report.md.

Implementation:

from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

csv_files = sorted(RAW_DIR.glob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
if not csv_files:
    raise FileNotFoundError("No CSV files found in data/raw")

csv_path = csv_files[0]
df = pd.read_csv(csv_path, nrows=5000, low_memory=False)

report = []
report.append("# Dataset Schema Report\n")
report.append(f"CSV: `{csv_path}`\n")
report.append("## Columns\n")

for col in df.columns:
    null_rate = df[col].isna().mean()
    report.append(f"- `{col}`: `{df[col].dtype}` null={null_rate:.2%}")

sample_cols = [
    c for c in [
        "id",
        "title",
        "original_title",
        "overview",
        "tagline",
        "genres",
        "release_date",
        "runtime",
        "vote_average",
        "vote_count",
        "popularity",
        "original_language",
        "adult",
        "status",
    ]
    if c in df.columns
]

report.append("\n## Sample Rows\n")
report.append(df[sample_cols].head(10).to_markdown(index=False))

out = PROCESSED_DIR / "schema_report.md"
out.write_text("\n".join(report), encoding="utf-8")

print("\n".join(report))
print(f"\nWrote {out}")
10. Data Preparation

Create scripts/03_prepare_movies.py.

Output:

data/processed/movies.parquet

Requirements:

Load the raw CSV.
Normalize column names to snake_case if needed.
Keep useful columns.
Drop rows without a usable title.
Drop adult movies by default if adult exists.
Drop unreleased movies if status exists.
Parse release_date.
Extract release_year.
Normalize runtime.
Normalize vote fields.
Create a stable integer row_id.
Preserve TMDB ID as tmdb_id.
Build search_text.
Save processed dataset to Parquet.
Support --limit.

Column alias idea:

COLUMN_ALIASES = {
    "id": "tmdb_id",
    "title": "title",
    "original_title": "original_title",
    "overview": "overview",
    "tagline": "tagline",
    "genres": "genres",
    "keywords": "keywords",
    "release_date": "release_date",
    "runtime": "runtime",
    "vote_average": "vote_average",
    "vote_count": "vote_count",
    "popularity": "popularity",
    "original_language": "original_language",
    "spoken_languages": "spoken_languages",
    "adult": "adult",
    "status": "status",
    "poster_path": "poster_path",
    "backdrop_path": "backdrop_path",
    "imdb_id": "imdb_id",
}

Create app/text_builder.py:

def safe_str(value) -> str:
    if value is None:
        return ""

    text = str(value)

    if text.lower() in {"nan", "none", "null"}:
        return ""

    return text.strip()


def build_movie_search_text(row: dict) -> str:
    title = safe_str(row.get("title"))
    original_title = safe_str(row.get("original_title"))
    overview = safe_str(row.get("overview"))
    tagline = safe_str(row.get("tagline"))
    genres = safe_str(row.get("genres"))
    keywords = safe_str(row.get("keywords"))
    language = safe_str(row.get("original_language"))
    release_year = safe_str(row.get("release_year"))
    runtime = safe_str(row.get("runtime"))
    vote_average = safe_str(row.get("vote_average"))

    parts = [
        f"Title: {title}",
        f"Original title: {original_title}" if original_title and original_title != title else "",
        f"Tagline: {tagline}" if tagline else "",
        f"Overview: {overview}" if overview else "",
        f"Genres: {genres}" if genres else "",
        f"Keywords: {keywords}" if keywords else "",
        f"Original language: {language}" if language else "",
        f"Release year: {release_year}" if release_year else "",
        f"Runtime minutes: {runtime}" if runtime else "",
        f"Average rating: {vote_average}" if vote_average else "",
    ]

    text = "\n".join(part for part in parts if part)
    return text[:4000]

Suggested default quality filters during prep or UI:

vote_count >= 50
vote_average >= 5.5
runtime >= 45
runtime <= 240
release_year >= 1960
adult == False
status == Released

Prefer applying these in the UI/search layer, not destructively during prep, except for adult/unreleased rows if desired.

11. Embedding Generation

Create scripts/04_build_embeddings.py.

Use Sentence Transformers.

Default model:

sentence-transformers/all-MiniLM-L6-v2

Alternative:

BAAI/bge-small-en-v1.5

Requirements:

Load data/processed/movies.parquet.
Embed search_text.
Use batching.
Normalize embeddings.
Save embeddings to data/processed/movie_embeddings.npy.
Save metadata to data/processed/movie_metadata.parquet.
Support --limit, --batch-size, and --model-name.

Implementation sketch:

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--batch-size", type=int, default=512)
parser.add_argument("--model-name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
args = parser.parse_args()

PROCESSED_DIR = Path("data/processed")

movies_path = PROCESSED_DIR / "movies.parquet"
embeddings_path = PROCESSED_DIR / "movie_embeddings.npy"
metadata_path = PROCESSED_DIR / "movie_metadata.parquet"

df = pd.read_parquet(movies_path)

if args.limit:
    df = df.head(args.limit).copy()

texts = df["search_text"].fillna("").astype(str).tolist()

model = SentenceTransformer(args.model_name)

all_embeddings = []

for start in tqdm(range(0, len(texts), args.batch_size)):
    batch = texts[start:start + args.batch_size]
    emb = model.encode(
        batch,
        batch_size=args.batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    all_embeddings.append(emb.astype(np.float32))

embeddings = np.vstack(all_embeddings).astype(np.float32)

np.save(embeddings_path, embeddings)
df.to_parquet(metadata_path, index=False)

print(f"Saved embeddings: {embeddings_path} shape={embeddings.shape}")
print(f"Saved metadata: {metadata_path} rows={len(df)}")
12. Turbovec Index

Create scripts/05_build_turbovec_index.py.

Use IdMapIndex.

Requirements:

Load embeddings.
Load metadata.
Use row_id as uint64 IDs.
Build both:
4-bit index
2-bit index
Save indexes to:
data/indexes/movies_4bit.tvim
data/indexes/movies_2bit.tvim

Implementation sketch:

from pathlib import Path
import numpy as np
import pandas as pd
from turbovec import IdMapIndex

PROCESSED_DIR = Path("data/processed")
INDEX_DIR = Path("data/indexes")
INDEX_DIR.mkdir(parents=True, exist_ok=True)

embeddings = np.load(PROCESSED_DIR / "movie_embeddings.npy").astype(np.float32)
metadata = pd.read_parquet(PROCESSED_DIR / "movie_metadata.parquet")

if "row_id" not in metadata.columns:
    raise ValueError("metadata must contain row_id")

ids = metadata["row_id"].to_numpy(dtype=np.uint64)
dim = embeddings.shape[1]

for bit_width in [4, 2]:
    index = IdMapIndex(dim=dim, bit_width=bit_width)
    index.add_with_ids(embeddings, ids)

    out = INDEX_DIR / f"movies_{bit_width}bit.tvim"
    index.write(str(out))

    print(f"Wrote {out}")
13. Search Architecture

Create app/search.py.

Search flow:

User enters a natural-language query.
Parse optional filters from the query.
Merge inferred filters with UI filters.
Embed the query.
Create an allowlist of candidate movie IDs using metadata filters.
Run Turbovec search.
Fetch matching metadata rows.
Rerank.
Return result cards.

Use Turbovec allowlist for filtered search:

scores, ids = index.search(query_embedding, k=50, allowlist=allowed_ids)

If no filters are active, search the full index.

If the allowlist has fewer than k, return only available results.

14. Search Public API

Create this public API in app/search.py:

from dataclasses import dataclass
from typing import Any


@dataclass
class SearchRequest:
    query: str
    k: int = 20
    bit_width: int = 4
    filters: dict[str, Any] | None = None


@dataclass
class SearchResult:
    row_id: int
    title: str
    release_year: int | None
    runtime: float | None
    vote_average: float | None
    vote_count: float | None
    genres: str | None
    overview: str | None
    semantic_score: float
    final_score: float
    why: str


@dataclass
class SearchResponse:
    query: str
    inferred_filters: dict[str, Any]
    candidate_count: int
    timing_ms: dict[str, float]
    results: list[SearchResult]


class MovieSearchEngine:
    def __init__(
        self,
        metadata_path: str,
        index_4bit_path: str,
        index_2bit_path: str,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        ...

    def search(self, request: SearchRequest) -> SearchResponse:
        ...

Acceptance:

Streamlit and optional FastAPI must call the same MovieSearchEngine.
No duplicated search logic in the UI.
Search engine loads model, metadata, and indexes once.
15. Filters

Create app/filters.py.

Supported filters:

min_year
max_year
min_runtime
max_runtime
min_vote_average
min_vote_count
language
include_adult
genres_include
genres_exclude
exclude_terms
max_popularity
min_popularity

Default filters:

DEFAULT_FILTERS = {
    "min_year": 1970,
    "max_year": None,
    "min_runtime": 45,
    "max_runtime": 140,
    "min_vote_average": 5.5,
    "min_vote_count": 50,
    "language": None,
    "include_adult": False,
}

Allowlist builder:

import numpy as np
import pandas as pd


def build_allowlist(df: pd.DataFrame, filters: dict) -> np.ndarray:
    mask = pd.Series(True, index=df.index)

    if filters.get("min_year") is not None and "release_year" in df:
        mask &= df["release_year"].fillna(0) >= filters["min_year"]

    if filters.get("max_year") is not None and "release_year" in df:
        mask &= df["release_year"].fillna(9999) <= filters["max_year"]

    if filters.get("min_runtime") is not None and "runtime" in df:
        mask &= df["runtime"].fillna(0) >= filters["min_runtime"]

    if filters.get("max_runtime") is not None and "runtime" in df:
        mask &= df["runtime"].fillna(9999) <= filters["max_runtime"]

    if filters.get("min_vote_average") is not None and "vote_average" in df:
        mask &= df["vote_average"].fillna(0) >= filters["min_vote_average"]

    if filters.get("min_vote_count") is not None and "vote_count" in df:
        mask &= df["vote_count"].fillna(0) >= filters["min_vote_count"]

    if not filters.get("include_adult", False) and "adult" in df:
        mask &= df["adult"].fillna(False) == False

    language = filters.get("language")
    if language and "original_language" in df:
        mask &= df["original_language"].fillna("") == language

    include_genres = filters.get("genres_include") or []
    if include_genres and "genres" in df:
        genres_text = df["genres"].fillna("").astype(str).str.lower()
        for genre in include_genres:
            mask &= genres_text.str.contains(str(genre).lower(), regex=False)

    exclude_genres = filters.get("genres_exclude") or []
    if exclude_genres and "genres" in df:
        genres_text = df["genres"].fillna("").astype(str).str.lower()
        for genre in exclude_genres:
            mask &= ~genres_text.str.contains(str(genre).lower(), regex=False)

    exclude_terms = filters.get("exclude_terms") or []
    if exclude_terms and "search_text" in df:
        search_text = df["search_text"].fillna("").astype(str).str.lower()
        for term in exclude_terms:
            mask &= ~search_text.str.contains(str(term).lower(), regex=False)

    return df.loc[mask, "row_id"].to_numpy(dtype=np.uint64)
16. Query Parser

Create app/query_parser.py.

Keep it simple and transparent.

Infer filters from phrases like:

"under 100 minutes" -> max_runtime = 100
"under 90 minutes" -> max_runtime = 90
"over 2 hours" -> min_runtime = 120
"after 2010" -> min_year = 2010
"before 2000" -> max_year = 1999
"not horror" -> genres_exclude = ["horror"]
"not depressing" -> exclude_terms += ["depressing", "bleak", "suicide", "grief"]
"not superhero" -> exclude_terms += ["superhero", "marvel", "dc comics"]
"not too obscure" -> min_vote_count = 200

Implementation sketch:

import re


def parse_query_filters(query: str) -> dict:
    q = query.lower()
    filters = {}

    under_minutes = re.search(r"under\s+(\d{2,3})\s*(minutes|min)?", q)
    if under_minutes:
        filters["max_runtime"] = int(under_minutes.group(1))

    after_year = re.search(r"after\s+(19\d{2}|20\d{2})", q)
    if after_year:
        filters["min_year"] = int(after_year.group(1))

    before_year = re.search(r"before\s+(19\d{2}|20\d{2})", q)
    if before_year:
        filters["max_year"] = int(before_year.group(1)) - 1

    genres_exclude = []
    exclude_terms = []

    if "not horror" in q:
        genres_exclude.append("horror")

    if "not depressing" in q:
        exclude_terms.extend(["depressing", "bleak", "suicide", "grief"])

    if "not superhero" in q or "no superheroes" in q:
        exclude_terms.extend(["superhero", "marvel", "dc comics"])

    if "not too obscure" in q:
        filters["min_vote_count"] = 200

    if genres_exclude:
        filters["genres_exclude"] = genres_exclude

    if exclude_terms:
        filters["exclude_terms"] = exclude_terms

    return filters
17. Ranking

Create app/ranking.py.

Use Turbovec score as the main signal and lightly adjust.

Ranking goals:

Prefer movies that are watchable tonight.
Avoid very obscure results unless requested.
Avoid very long movies unless requested.
Prefer enough votes to be trustworthy.
Prefer exact constraint matches.

Implementation:

def rerank_results(results: list[dict], query: str) -> list[dict]:
    query_l = query.lower()

    wants_short = any(x in query_l for x in ["short", "quick", "tonight", "under 100", "under 90"])
    wants_obscure = any(x in query_l for x in ["obscure", "hidden gem", "weird", "underrated"])
    wants_long = any(x in query_l for x in ["epic", "long", "slow burn"])

    reranked = []

    for item in results:
        score = float(item["semantic_score"])

        vote_average = item.get("vote_average") or 0
        vote_count = item.get("vote_count") or 0
        runtime = item.get("runtime") or 0
        popularity = item.get("popularity") or 0

        if vote_average >= 7:
            score += 0.03

        if vote_count >= 500:
            score += 0.02

        if wants_short and runtime and runtime <= 105:
            score += 0.04

        if runtime and runtime > 160 and not wants_long:
            score -= 0.04

        if vote_count < 20 and not wants_obscure:
            score -= 0.05

        if popularity < 0.5 and not wants_obscure:
            score -= 0.02

        item["final_score"] = score
        reranked.append(item)

    return sorted(reranked, key=lambda x: x["final_score"], reverse=True)
18. Why It Matched

Create a lightweight explanation without an LLM.

def explain_match(movie: dict, query: str, filters: dict) -> str:
    reasons = []

    year = movie.get("release_year")
    runtime = movie.get("runtime")
    rating = movie.get("vote_average")
    genres = str(movie.get("genres") or "")

    if runtime and filters.get("max_runtime") and runtime <= filters["max_runtime"]:
        reasons.append(f"fits the {filters['max_runtime']}-minute limit")

    if year and filters.get("min_year") and year >= filters["min_year"]:
        reasons.append(f"released after {filters['min_year']}")

    if rating and rating >= 7:
        reasons.append(f"strong audience rating ({rating:.1f})")

    q = query.lower()
    genres_l = genres.lower()

    if "thriller" in q and "thriller" in genres_l:
        reasons.append("matches the thriller mood")

    if "sci-fi" in q and ("science fiction" in genres_l or "sci-fi" in genres_l):
        reasons.append("matches the sci-fi request")

    if "funny" in q and "comedy" in genres_l:
        reasons.append("matches the comedy request")

    if not reasons:
        reasons.append("semantically close to your query")

    return ", ".join(reasons)
19. Streamlit UI

Create app/ui_streamlit.py.

Run:

streamlit run app/ui_streamlit.py

UI requirements:

Page title:
"Find Me a Movie I Can Actually Watch Tonight"
Main search input placeholder:
"tense but not depressing, under 100 minutes, after 2010"
Sidebar filters:
min year
max year
max runtime
min rating
min vote count
language
include adult toggle
bit width selector: 4-bit or 2-bit
result count
Result card fields:
title
year
runtime
vote average
vote count
genres
overview
semantic score
final score
why it matched
Example query buttons:
"short emotional indie movie I can finish tonight"
"80s action energy but modern"
"beautiful, slow, weird, but not too obscure"
"tense thriller but not horror"
"funny sci-fi with heart"
"philosophical movie under 110 minutes"
Show inferred filters.
Show search timing:
query embedding time
allowlist building time
Turbovec search time
total time
Add a "Blog mode" expander:
raw result JSON
candidate count
index used
index file size

Loading messages:

"Embedding your indecision..."
"Searching for something watchable..."
"Avoiding 3-hour movies..."

Empty state:

"No good movie-night matches. Try relaxing the runtime or vote-count filters."
20. Optional FastAPI API

Only build this after Streamlit works.

Create app/api.py.

Endpoints:

GET /health
POST /search
GET /movies/{row_id}

Request body:

{
  "query": "tense but not depressing, under 100 minutes, after 2010",
  "k": 20,
  "filters": {
    "min_year": 2010,
    "max_runtime": 100,
    "min_vote_average": 6.0,
    "min_vote_count": 100,
    "include_adult": false
  },
  "bit_width": 4
}

Response shape:

{
  "query": "...",
  "inferred_filters": {},
  "candidate_count": 12345,
  "timing_ms": {
    "embedding": 12.3,
    "allowlist": 5.4,
    "search": 2.1,
    "total": 25.0
  },
  "results": [
    {
      "row_id": 123,
      "title": "Example Movie",
      "release_year": 2014,
      "runtime": 96,
      "vote_average": 7.2,
      "vote_count": 1200,
      "genres": "Drama, Thriller",
      "overview": "...",
      "semantic_score": 0.72,
      "final_score": 0.78,
      "why": "Matches tense thriller mood, short runtime, post-2010 constraint"
    }
  ]
}
21. Benchmark Script

Create scripts/06_benchmark_search.py.

Queries:

QUERIES = [
    "tense but not depressing, under 100 minutes, after 2010",
    "80s action energy but modern",
    "beautiful, slow, weird, but not too obscure",
    "short emotional indie movie I can finish tonight",
    "funny sci-fi with heart",
    "philosophical movie under 110 minutes",
    "crime thriller with great pacing",
    "cozy animated movie for adults",
    "romantic movie that is not cheesy",
    "horror game feeling but as a movie",
]

Compare:

4-bit Turbovec search without filters.
4-bit Turbovec search with filters.
2-bit Turbovec search with filters.
Keyword baseline using simple text contains.
Optional brute-force exact cosine baseline on a sample of 50k embeddings.

Metrics:

latency
candidate count
top 10 result titles
index file size
rough memory usage
subjective result quality notes

Output:

blog/benchmark_results.md
data/processed/benchmark_results.json

Example output table:

| Query | Method | Latency ms | Candidate count | Top result | Notes |
|---|---:|---:|---:|---|---|
| tense but not depressing... | 4-bit + filters | 12.4 | 18,203 | Example Movie | Best balance |
22. Tests

Write minimal tests.

tests/test_text_builder.py:

Handles missing fields.
Does not output "nan".
Includes title and overview.
Includes genres if present.

tests/test_filters.py:

Filters by runtime.
Filters by year.
Filters adult content.
Filters language.
Handles missing columns gracefully.

tests/test_search_contract.py:

SearchRequest can be constructed.
SearchResponse shape is stable.
Search engine can be initialized with test fixtures.
Search returns at most k results.
23. Edge Cases

Handle:

Missing overview.
Missing runtime.
Missing release date.
Non-numeric ratings.
Very old movies.
Duplicate titles.
Movies with almost no votes.
Empty allowlist.
Query with only filters and no semantic content.
Query with negative terms.
Dataset columns changing.
Full dataset too large for local machine.
Embedding script interrupted midway.
24. Performance Constraints

First version:

10k to 100k movies.
Query latency under 500ms after model/index load.
Streamlit app responsive after warm-up.

Blog version:

100k to 300k movies.
Compare 2-bit and 4-bit index sizes.
Show query timings.
Show subjective result quality.

Full version:

Attempt the whole dataset if hardware allows.
Avoid re-embedding if files already exist.
Support CLI arguments:
--limit
--model-name
--batch-size
--force
25. Pipeline Commands

Small run:

python scripts/01_download_dataset.py
python scripts/02_inspect_dataset.py
python scripts/03_prepare_movies.py --limit 10000
python scripts/04_build_embeddings.py --limit 10000 --batch-size 512
python scripts/05_build_turbovec_index.py
streamlit run app/ui_streamlit.py

Larger run:

python scripts/03_prepare_movies.py --limit 200000
python scripts/04_build_embeddings.py --limit 200000 --batch-size 512
python scripts/05_build_turbovec_index.py
python scripts/06_benchmark_search.py
streamlit run app/ui_streamlit.py
26. Product Details

Result card example:

Arrival (2016)
116 min · Rating 7.6 · 18,000 votes · Science Fiction, Drama

A linguist works with the military to communicate with alien lifeforms after twelve mysterious spacecraft appear around the world.

Why it matched:
philosophical sci-fi, strong rating, under 120 minutes, emotionally serious but not action-first
27. Optional Enhancements

Only after MVP works:

Add poster images using TMDB image URLs if poster_path exists.
Add "More like this but..." search.
Add anti-search / negative query support.
Add local SQLite or DuckDB metadata store.
Add exact cosine baseline.
Add cross-encoder reranker for top 100 results.
Add saved watchlist.
Add benchmark charts.
Add deployable FastAPI backend.
Add React frontend.
28. Blog Post Angle

Working title:

I Built a Movie Search Engine for People Too Tired to Choose a Movie

Alternative titles:

Finding a Movie I Can Actually Watch Tonight with Vector Search
Movie Recommendations Are Broken, So I Built a Vibe Search Engine
Using Turbovec to Search 1M Movies by Mood, Not Genre
I Used Compressed Vectors to Fix Movie Night Decision Fatigue

Blog outline:

# I Built a Movie Search Engine for People Too Tired to Choose a Movie

## The problem

Streaming catalogs are huge, but search is still keyword-first. Real movie decisions are emotional and constrained.

"I want something tense but not depressing, under 100 minutes, after 2010."

## The dataset

Use the Kaggle TMDB movies dataset.

## The idea

Turn every movie into searchable text:

title + overview + genres + keywords + tagline + metadata

## The vector index

Use Sentence Transformers to create embeddings.

Use Turbovec to compress and search them locally.

## Why filters matter

Vector search alone can find the vibe, but it cannot guarantee:

runtime < 100
year > 2010
enough ratings
not adult
not horror

## Building the search flow

query -> embedding -> metadata allowlist -> Turbovec search -> rerank -> result cards

## Demo queries

Show weird, natural-language examples.

## 2-bit vs 4-bit

Compare index size, latency, and subjective quality.

## What worked

Semantic mood search is much better than genre search for fuzzy intent.

## What failed

Some metadata is messy.
Some movie descriptions are too generic.
Negative intent is hard without better query parsing or reranking.

## Final thoughts

The best movie search is hybrid: vectors for vibe, filters for reality.
29. Definition of Done

MVP is done when:

Dataset downloads with kagglehub.
Processed Parquet exists.
Embeddings .npy exists.
2-bit and 4-bit Turbovec indexes exist.
Streamlit app runs.
User can search natural-language movie vibes.
User can filter by runtime, year, rating, vote count, and language.
Results show title, year, runtime, rating, genres, overview, and explanation.
App shows search timings.
Benchmark script creates blog/benchmark_results.md.
README explains how to run everything.

Do not build auth, deployments, accounts, or complex backend logic until the demo works.
