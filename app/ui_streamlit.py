import warnings
warnings.filterwarnings("ignore", message=".*torchvision.*")
warnings.filterwarnings("ignore", message=".*CUDA.*")

import streamlit as st

from app.config import DEFAULT_FILTERS, INDEX_DIR, PROCESSED_DIR
from app.schemas import SearchRequest
from app.search import MovieSearchEngine

EXAMPLE_QUERIES = [
    "short emotional indie movie I can finish tonight",
    "80s action energy but modern",
    "beautiful, slow, weird, but not too obscure",
    "tense thriller but not horror",
    "funny sci-fi with heart",
    "philosophical movie under 110 minutes",
]


@st.cache_resource
def load_engine():
    return MovieSearchEngine()


st.set_page_config(page_title="Find Me a Movie I Can Actually Watch Tonight", page_icon="🎬")
st.title("🎬 Find Me a Movie I Can Actually Watch Tonight")

with st.spinner("Loading model, index, and metadata..."):
    engine = load_engine()

st.sidebar.header("Filters")

min_year = st.sidebar.slider("Min year", 1960, 2025, 1970)
max_year = st.sidebar.slider("Max year", 1960, 2025, 2025)
max_runtime = st.sidebar.slider("Max runtime (min)", 60, 300, 140)
min_rating = st.sidebar.slider("Min rating", 0.0, 10.0, 5.5, 0.5)
min_votes = st.sidebar.slider("Min vote count", 0, 1000, 50, 10)
language = st.sidebar.selectbox("Language", [None, "en", "fr", "es", "de", "ja", "ko", "zh"], format_func=lambda x: "All" if x is None else x)
include_adult = st.sidebar.checkbox("Include adult", value=False)
bit_width = st.sidebar.radio("Index bit width", [4, 2], horizontal=True)
result_count = st.sidebar.slider("Results", 5, 50, 20)

query = st.text_input(
    "What kind of movie do you want to watch?",
    placeholder="tense but not depressing, under 100 minutes, after 2010",
)

col1, col2, col3 = st.columns(3)
for i, eq in enumerate(EXAMPLE_QUERIES):
    col = [col1, col2, col3][i % 3]
    if col.button(eq, key=f"eq_{i}"):
        query = eq
        st.rerun()

if not query:
    st.info("Type a query above or click an example to search.")
    st.stop()

ui_filters = {
    "min_year": min_year,
    "max_year": max_year if max_year < 2025 else None,
    "max_runtime": max_runtime,
    "min_vote_average": min_rating,
    "min_vote_count": min_votes,
    "language": language,
    "include_adult": include_adult,
}

with st.spinner("Searching for something watchable..."):
    request = SearchRequest(query=query, k=result_count, bit_width=bit_width, filters=ui_filters)
    response = engine.search(request)

if response.inferred_filters:
    st.caption(f"Inferred filters: {response.inferred_filters}")

st.caption(f"{response.candidate_count:,} candidates | " + " | ".join(f"{k}: {v:.1f}ms" for k, v in response.timing_ms.items()))

if not response.results:
    st.warning("No good movie-night matches. Try relaxing the runtime or vote-count filters.")
    st.stop()

for result in response.results:
    with st.container():
        header_parts = []
        if result.release_year:
            header_parts.append(str(result.release_year))
        if result.runtime:
            header_parts.append(f"{int(result.runtime)} min")
        if result.vote_average:
            header_parts.append(f"Rating {result.vote_average:.1f}")
        if result.vote_count:
            header_parts.append(f"{int(result.vote_count):,} votes")

        sub = " · ".join(header_parts)
        st.subheader(f"{result.title}")
        if sub:
            st.caption(sub)
        if result.genres:
            st.caption(result.genres)
        if result.overview:
            st.write(result.overview[:300] + ("..." if len(result.overview or "") > 300 else ""))
        st.caption(f"Score: {result.final_score:.3f} (semantic: {result.semantic_score:.3f})")
        st.caption(f"Why: {result.why}")
        st.divider()

with st.expander("Raw output"):
    import dataclasses
    st.json({
        "query": response.query,
        "inferred_filters": response.inferred_filters,
        "candidate_count": response.candidate_count,
        "timing_ms": response.timing_ms,
        "results": [dataclasses.asdict(r) for r in response.results],
    })

    for bw in [4, 2]:
        p = INDEX_DIR / f"movies_{bw}bit.tvim"
        if p.exists():
            st.write(f"{bw}-bit index: {p.stat().st_size / 1024 / 1024:.2f} MB")
