from app.schemas import SearchRequest, SearchResponse, SearchResult


def test_search_request_construction():
    req = SearchRequest(query="test query")
    assert req.query == "test query"
    assert req.k == 20
    assert req.bit_width == 4
    assert req.filters is None


def test_search_request_custom():
    req = SearchRequest(query="test", k=10, bit_width=2, filters={"min_year": 2000})
    assert req.k == 10
    assert req.bit_width == 2
    assert req.filters["min_year"] == 2000


def test_search_result_fields():
    r = SearchResult(
        row_id=1, title="Test", release_year=2020, runtime=95.0,
        vote_average=7.5, vote_count=500, genres="Drama",
        overview="A test movie", semantic_score=0.8, final_score=0.85,
        why="semantically close",
    )
    assert r.title == "Test"
    assert r.final_score > r.semantic_score


def test_search_response_shape():
    resp = SearchResponse(
        query="test", inferred_filters={}, candidate_count=100,
        timing_ms={"total": 50.0}, results=[],
    )
    assert resp.query == "test"
    assert resp.candidate_count == 100
    assert len(resp.results) == 0
