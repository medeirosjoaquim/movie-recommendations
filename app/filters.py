import numpy as np
import pandas as pd


def build_allowlist(df: pd.DataFrame, filters: dict) -> np.ndarray:
    mask = pd.Series(True, index=df.index)

    if filters.get("min_year") is not None and "release_year" in df:
        mask &= df["release_year"].fillna(0) >= filters["min_year"]

    if filters.get("max_year") is not None and "release_year" in df:
        mask &= df["release_year"].fillna(9999) <= filters["max_year"]

    if filters.get("min_runtime") is not None and "runtime" in df:
        mask &= df["runtime"].fillna(0) >= filters["min_runtime"]

    if filters.get("max_runtime") is not None and "runtime" in df:
        mask &= df["runtime"].fillna(9999) <= filters["max_runtime"]

    if filters.get("min_vote_average") is not None and "vote_average" in df:
        mask &= df["vote_average"].fillna(0) >= filters["min_vote_average"]

    if filters.get("min_vote_count") is not None and "vote_count" in df:
        mask &= df["vote_count"].fillna(0) >= filters["min_vote_count"]

    if not filters.get("include_adult", False) and "adult" in df:
        mask &= df["adult"].fillna(False) == False

    if filters.get("min_popularity") is not None and "popularity" in df:
        mask &= df["popularity"].fillna(0) >= filters["min_popularity"]

    if filters.get("max_popularity") is not None and "popularity" in df:
        mask &= df["popularity"].fillna(9999) <= filters["max_popularity"]

    language = filters.get("language")
    if language and "original_language" in df:
        mask &= df["original_language"].fillna("") == language

    include_genres = filters.get("genres_include") or []
    if include_genres and "genres" in df:
        genres_text = df["genres"].fillna("").astype(str).str.lower()
        for genre in include_genres:
            mask &= genres_text.str.contains(str(genre).lower(), regex=False)

    exclude_genres = filters.get("genres_exclude") or []
    if exclude_genres and "genres" in df:
        genres_text = df["genres"].fillna("").astype(str).str.lower()
        for genre in exclude_genres:
            mask &= ~genres_text.str.contains(str(genre).lower(), regex=False)

    exclude_terms = filters.get("exclude_terms") or []
    if exclude_terms and "search_text" in df:
        search_text = df["search_text"].fillna("").astype(str).str.lower()
        for term in exclude_terms:
            mask &= ~search_text.str.contains(str(term).lower(), regex=False)

    return df.loc[mask, "row_id"].to_numpy(dtype=np.uint64)
