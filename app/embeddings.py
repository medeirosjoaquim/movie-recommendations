from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import PROCESSED_DIR


class EmbeddingEngine:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_embedding_dimension()

    def encode_texts(self, texts: list[str], batch_size: int = 512) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        emb = self.model.encode(
            [query],
            normalize_embeddings=True,
        )
        return emb.astype(np.float32)
