import argparse
from pathlib import Path

import pandas as pd

from app.config import PROCESSED_DIR, RAW_DIR
from app.text_builder import build_movie_search_text

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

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

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

csv_files = sorted(RAW_DIR.glob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
if not csv_files:
    raise FileNotFoundError("No CSV files found in data/raw")

csv_path = csv_files[0]
print(f"Loading {csv_path}...")

df = pd.read_csv(csv_path, low_memory=False)

if args.limit:
    df = df.head(args.limit).copy()
    print(f"Limited to {args.limit} rows")

keep_cols = [c for c in COLUMN_ALIASES if c in df.columns]
df = df[keep_cols].copy()

rename_map = {k: v for k, v in COLUMN_ALIASES.items() if k in df.columns}
df = df.rename(columns=rename_map)

if "title" in df.columns:
    df = df.dropna(subset=["title"])
    df = df[df["title"].astype(str).str.strip() != ""]

if "adult" in df.columns:
    adult_col = df["adult"].astype(str).str.lower()
    df = df[~adult_col.isin(["true", "1"])]

if "status" in df.columns:
    df = df[df["status"].astype(str).str.strip().str.lower() == "released"]

if "release_date" in df.columns:
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_year"] = df["release_date"].dt.year.astype("Int64")
else:
    df["release_year"] = pd.Series(dtype="Int64", index=df.index)

if "runtime" in df.columns:
    df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")

if "vote_average" in df.columns:
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce")

if "vote_count" in df.columns:
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce")

if "popularity" in df.columns:
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce")

df = df.reset_index(drop=True)
df["row_id"] = df.index.astype("int64")

print("Building search text...")
search_texts = []
for _, row in df.iterrows():
    search_texts.append(build_movie_search_text(row.to_dict()))
df["search_text"] = search_texts

out = PROCESSED_DIR / "movies.parquet"
df.to_parquet(out, index=False)

print(f"Saved {len(df)} movies to {out}")
print(f"Columns: {list(df.columns)}")
