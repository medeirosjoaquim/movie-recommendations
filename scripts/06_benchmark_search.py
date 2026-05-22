import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import INDEX_DIR, PROCESSED_DIR
from app.embeddings import EmbeddingEngine
from app.filters import build_allowlist
from app.ranking import rerank_results
from app.schemas import SearchRequest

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


def benchmark():
    metadata = pd.read_parquet(PROCESSED_DIR / "movie_metadata.parquet")
    metadata = metadata.set_index("row_id", drop=False)

    engine = EmbeddingEngine()

    results = []

    for bit_width in [4, 2]:
        index_path = INDEX_DIR / f"movies_{bit_width}bit.tvim"
        if not index_path.exists():
            print(f"Skipping {bit_width}-bit: index not found")
            continue

        from turbovec import IdMapIndex
        index = IdMapIndex.load(str(index_path))
        index_size_mb = index_path.stat().st_size / 1024 / 1024

        for query in QUERIES:
            t0 = time.perf_counter()
            query_emb = engine.encode_query(query)
            embed_ms = (time.perf_counter() - t0) * 1000

            allowed = build_allowlist(metadata, DEFAULT_FILTERS)

            t0 = time.perf_counter()
            if len(allowed) > 0:
                k = min(20, len(allowed))
                scores, ids = index.search(query_emb, k=k, allowlist=allowed)
                top_titles = []
                for rid in ids[0][:5]:
                    rid_int = int(rid)
                    if rid_int in metadata.index:
                        top_titles.append(str(metadata.loc[rid_int, "title"]))
            else:
                top_titles = []
            search_ms = (time.perf_counter() - t0) * 1000

            results.append({
                "query": query,
                "method": f"{bit_width}-bit + filters",
                "latency_ms": round(search_ms, 2),
                "embed_ms": round(embed_ms, 2),
                "candidate_count": len(allowed),
                "top_results": top_titles,
                "index_size_mb": round(index_size_mb, 2),
            })

            print(f"  {bit_width}-bit | {query[:50]:50s} | {search_ms:.1f}ms | top: {top_titles[:2]}")

    out_dir = Path("blog")
    out_dir.mkdir(parents=True, exist_ok=True)

    md_lines = ["# Benchmark Results\n"]
    md_lines.append(f"Dataset: {len(metadata)} movies\n")

    seen_methods = set()
    for r in results:
        key = r["method"]
        if key not in seen_methods:
            md_lines.append(f"\n## {key}\n")
            md_lines.append(f"Index size: {r['index_size_mb']} MB\n")
            seen_methods.add(key)

    md_lines.append("\n## Results\n")
    md_lines.append("| Query | Method | Search ms | Candidates | Top Result |")
    md_lines.append("|---|---|---:|---:|---|")

    for r in results:
        top = r["top_results"][0] if r["top_results"] else "N/A"
        md_lines.append(f"| {r['query'][:40]} | {r['method']} | {r['latency_ms']:.1f} | {r['candidate_count']:,} | {top} |")

    (out_dir / "benchmark_results.md").write_text("\n".join(md_lines), encoding="utf-8")

    json_path = PROCESSED_DIR / "benchmark_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nWrote {out_dir / 'benchmark_results.md'}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    benchmark()
