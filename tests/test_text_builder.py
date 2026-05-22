from app.text_builder import build_movie_search_text, safe_str


def test_safe_str_none():
    assert safe_str(None) == ""


def test_safe_str_nan():
    assert safe_str("nan") == ""
    assert safe_str("NaN") == ""
    assert safe_str("none") == ""


def test_safe_str_normal():
    assert safe_str("hello") == "hello"
    assert safe_str("  hello  ") == "hello"


def test_build_text_handles_missing_fields():
    row = {}
    text = build_movie_search_text(row)
    assert text == ""


def test_build_text_includes_title():
    row = {"title": "The Matrix"}
    text = build_movie_search_text(row)
    assert "The Matrix" in text


def test_build_text_includes_overview():
    row = {"title": "Test", "overview": "A great movie about stuff"}
    text = build_movie_search_text(row)
    assert "A great movie about stuff" in text


def test_build_text_includes_genres():
    row = {"title": "Test", "genres": "Action, Sci-Fi"}
    text = build_movie_search_text(row)
    assert "Action, Sci-Fi" in text


def test_build_text_no_nan_output():
    row = {"title": "Test", "overview": float("nan"), "tagline": None}
    text = build_movie_search_text(row)
    assert "nan" not in text.lower()
    assert "None" not in text


def test_build_text_truncation():
    row = {"title": "T", "overview": "x" * 5000}
    text = build_movie_search_text(row)
    assert len(text) <= 4000
