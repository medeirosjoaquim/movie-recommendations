import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from app.config import PROCESSED_DIR
from app.embeddings import EmbeddingEngine

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--batch-size", type=int, default=512)
parser.add_argument("--model-name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
args = parser.parse_args()

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

movies_path = PROCESSED_DIR / "movies.parquet"
embeddings_path = PROCESSED_DIR / "movie_embeddings.npy"
metadata_path = PROCESSED_DIR / "movie_metadata.parquet"

print(f"Loading {movies_path}...")
df = pd.read_parquet(movies_path)

if args.limit:
    df = df.head(args.limit).copy()

texts = df["search_text"].fillna("").astype(str).tolist()

print(f"Embedding {len(texts)} movies with {args.model_name}...")
engine = EmbeddingEngine(model_name=args.model_name)

all_embeddings = []
for start in tqdm(range(0, len(texts), args.batch_size), desc="Encoding batches"):
    batch = texts[start : start + args.batch_size]
    emb = engine.encode_texts(batch, batch_size=args.batch_size)
    all_embeddings.append(emb)

embeddings = np.vstack(all_embeddings).astype(np.float32)

np.save(embeddings_path, embeddings)
df.to_parquet(metadata_path, index=False)

print(f"Saved embeddings: {embeddings_path} shape={embeddings.shape}")
print(f"Saved metadata: {metadata_path} rows={len(df)}")
print(f"Embedding dim: {embeddings.shape[1]}")
