import numpy as np
import pandas as pd

from app.filters import build_allowlist


def _make_df(n=10, **overrides):
    data = {
        "row_id": list(range(n)),
        "release_year": [2000 + i for i in range(n)],
        "runtime": [90.0 + i * 5 for i in range(n)],
        "vote_average": [6.0 + i * 0.2 for i in range(n)],
        "vote_count": [100.0 + i * 50 for i in range(n)],
        "adult": [False] * n,
        "original_language": ["en"] * n,
        "genres": ["Drama"] * n,
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_filter_by_min_year():
    df = _make_df()
    result = build_allowlist(df, {"min_year": 2005})
    assert all(df.loc[df["row_id"].isin(result), "release_year"] >= 2005)


def test_filter_by_max_runtime():
    df = _make_df()
    result = build_allowlist(df, {"max_runtime": 100})
    assert all(df.loc[df["row_id"].isin(result), "runtime"] <= 100)


def test_filter_adult():
    df = _make_df(adult=[False] * 5 + [True] * 5)
    result = build_allowlist(df, {"include_adult": False})
    assert len(result) == 5


def test_filter_language():
    df = _make_df(original_language=["en"] * 5 + ["fr"] * 5)
    result = build_allowlist(df, {"language": "fr"})
    assert len(result) == 5


def test_missing_columns_graceful():
    df = pd.DataFrame({"row_id": [0, 1, 2]})
    result = build_allowlist(df, {"min_year": 2000, "max_runtime": 100})
    assert len(result) == 3


def test_empty_result():
    df = _make_df()
    result = build_allowlist(df, {"min_year": 3000})
    assert len(result) == 0
