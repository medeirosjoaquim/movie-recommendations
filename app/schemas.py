from dataclasses import dataclass, field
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
