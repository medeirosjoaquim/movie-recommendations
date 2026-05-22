from pathlib import Path

import numpy as np
from turbovec import IdMapIndex

from app.config import INDEX_DIR


def load_index(path: str | Path) -> IdMapIndex:
    return IdMapIndex.load(str(path))


def build_index(
    embeddings: np.ndarray,
    ids: np.ndarray,
    dim: int,
    bit_width: int,
    output_path: str | Path,
) -> IdMapIndex:
    index = IdMapIndex(dim=dim, bit_width=bit_width)
    index.add_with_ids(embeddings, ids)
    index.write(str(output_path))
    return index


def get_index_paths() -> dict[str, Path]:
    return {
        4: INDEX_DIR / "movies_4bit.tvim",
        2: INDEX_DIR / "movies_2bit.tvim",
    }
