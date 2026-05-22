import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import DEFAULT_FILTERS, PROCESSED_DIR
from app.embeddings import EmbeddingEngine
from app.filters import build_allowlist
from app.index_store import get_index_paths
from app.query_parser import parse_query_filters
from app.ranking import explain_match, rerank_results
from app.schemas import SearchRequest, SearchResponse, SearchResult
from app.text_builder import safe_str


class MovieSearchEngine:
    def __init__(
        self,
        metadata_path: str | Path | None = None,
        index_dir: str | Path | None = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.metadata_path = Path(metadata_path) if metadata_path else PROCESSED_DIR / "movie_metadata.parquet"
        self.model_name = model_name

        index_dir = Path(index_dir) if index_dir else get_index_paths()

        t0 = time.perf_counter()
        self.metadata = pd.read_parquet(self.metadata_path)
        self.metadata = self.metadata.set_index("row_id", drop=False)
        self.load_ms = (time.perf_counter() - t0) * 1000

        self.indexes: dict[int, "IdMapIndex"] = {}
        if isinstance(index_dir, dict):
            for bit_width, path in index_dir.items():
                if path.exists():
                    from turbovec import IdMapIndex
                    self.indexes[bit_width] = IdMapIndex.load(str(path))
        elif index_dir.exists():
            for bit_width, path in get_index_paths().items():
                if path.exists():
                    from turbovec import IdMapIndex
                    self.indexes[bit_width] = IdMapIndex.load(str(path))

        self.embedder = EmbeddingEngine(model_name)

    def search(self, request: SearchRequest) -> SearchResponse:
        timing = {}
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        inferred = parse_query_filters(request.query)
        timing["parse"] = (time.perf_counter() - t0) * 1000

        merged_filters = {**DEFAULT_FILTERS}
        if request.filters:
            merged_filters.update(request.filters)
        merged_filters.update(inferred)

        t0 = time.perf_counter()
        query_emb = self.embedder.encode_query(request.query)
        timing["embedding"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        allowed_ids = build_allowlist(self.metadata, merged_filters)
        candidate_count = len(allowed_ids)
        timing["allowlist"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        index = self.indexes.get(request.bit_width)
        if index is None:
            available = list(self.indexes.keys())
            if not available:
                raise RuntimeError("No indexes loaded")
            index = self.indexes[available[0]]

        if candidate_count == 0:
            raw_scores = np.array([], dtype=np.float32)
            raw_ids = np.array([], dtype=np.uint64)
        elif candidate_count < request.k:
            scores_out, ids_out = index.search(query_emb, k=candidate_count, allowlist=allowed_ids)
            raw_scores = scores_out[0]
            raw_ids = ids_out[0]
        else:
            scores_out, ids_out = index.search(query_emb, k=request.k, allowlist=allowed_ids)
            raw_scores = scores_out[0]
            raw_ids = ids_out[0]
        timing["search"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        results_raw = []
        for score, rid in zip(raw_scores, raw_ids):
            rid_int = int(rid)
            if rid_int not in self.metadata.index:
                continue
            row = self.metadata.loc[rid_int]
            results_raw.append({
                "row_id": rid_int,
                "title": safe_str(row.get("title")),
                "release_year": row.get("release_year"),
                "runtime": row.get("runtime"),
                "vote_average": row.get("vote_average"),
                "vote_count": row.get("vote_count"),
                "popularity": row.get("popularity"),
                "genres": safe_str(row.get("genres")),
                "overview": safe_str(row.get("overview")),
                "semantic_score": float(score),
            })

        results_raw = rerank_results(results_raw, request.query)

        results = []
        for item in results_raw:
            why = explain_match(item, request.query, merged_filters)
            results.append(SearchResult(
                row_id=item["row_id"],
                title=item["title"],
                release_year=item.get("release_year"),
                runtime=item.get("runtime"),
                vote_average=item.get("vote_average"),
                vote_count=item.get("vote_count"),
                genres=item.get("genres"),
                overview=item.get("overview"),
                semantic_score=item["semantic_score"],
                final_score=item["final_score"],
                why=why,
            ))
        timing["rerank"] = (time.perf_counter() - t0) * 1000

        timing["total"] = (time.perf_counter() - t_start) * 1000

        return SearchResponse(
            query=request.query,
            inferred_filters=inferred,
            candidate_count=candidate_count,
            timing_ms=timing,
            results=results,
        )
