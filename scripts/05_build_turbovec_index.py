from pathlib import Path

import numpy as np
import pandas as pd
from turbovec import IdMapIndex

from app.config import INDEX_DIR, PROCESSED_DIR

INDEX_DIR.mkdir(parents=True, exist_ok=True)

embeddings = np.load(PROCESSED_DIR / "movie_embeddings.npy").astype(np.float32)
metadata = pd.read_parquet(PROCESSED_DIR / "movie_metadata.parquet")

if "row_id" not in metadata.columns:
    raise ValueError("metadata must contain row_id")

ids = metadata["row_id"].to_numpy(dtype=np.uint64)
dim = embeddings.shape[1]

print(f"Building indexes for {len(embeddings)} vectors, dim={dim}")

for bit_width in [4, 2]:
    index = IdMapIndex(dim=dim, bit_width=bit_width)
    index.add_with_ids(embeddings, ids)

    out = INDEX_DIR / f"movies_{bit_width}bit.tvim"
    index.write(str(out))

    size_mb = out.stat().st_size / 1024 / 1024
    print(f"Wrote {out} ({size_mb:.2f} MB)")
