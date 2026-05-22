def rerank_results(results: list[dict], query: str) -> list[dict]:
    query_l = query.lower()

    wants_short = any(x in query_l for x in ["short", "quick", "tonight", "under 100", "under 90"])
    wants_obscure = any(x in query_l for x in ["obscure", "hidden gem", "weird", "underrated"])
    wants_long = any(x in query_l for x in ["epic", "long", "slow burn"])

    reranked = []

    for item in results:
        score = float(item["semantic_score"])

        vote_average = item.get("vote_average") or 0
        vote_count = item.get("vote_count") or 0
        runtime = item.get("runtime") or 0
        popularity = item.get("popularity") or 0

        if vote_average >= 7:
            score += 0.03

        if vote_count >= 500:
            score += 0.02

        if wants_short and runtime and runtime <= 105:
            score += 0.04

        if runtime and runtime > 160 and not wants_long:
            score -= 0.04

        if vote_count < 20 and not wants_obscure:
            score -= 0.05

        if popularity < 0.5 and not wants_obscure:
            score -= 0.02

        item["final_score"] = score
        reranked.append(item)

    return sorted(reranked, key=lambda x: x["final_score"], reverse=True)


def explain_match(movie: dict, query: str, filters: dict) -> str:
    reasons = []

    year = movie.get("release_year")
    runtime = movie.get("runtime")
    rating = movie.get("vote_average")
    genres = str(movie.get("genres") or "")

    if runtime and filters.get("max_runtime") and runtime <= filters["max_runtime"]:
        reasons.append(f"fits the {filters['max_runtime']}-minute limit")

    if year and filters.get("min_year") and year >= filters["min_year"]:
        reasons.append(f"released after {filters['min_year']}")

    if rating and rating >= 7:
        reasons.append(f"strong audience rating ({rating:.1f})")

    q = query.lower()
    genres_l = genres.lower()

    if "thriller" in q and "thriller" in genres_l:
        reasons.append("matches the thriller mood")

    if "sci-fi" in q and ("science fiction" in genres_l or "sci-fi" in genres_l):
        reasons.append("matches the sci-fi request")

    if "funny" in q and "comedy" in genres_l:
        reasons.append("matches the comedy request")

    if "indie" in q and ("independent" in genres_l or "indie" in genres_l):
        reasons.append("matches the indie vibe")

    if "animated" in q and "animation" in genres_l:
        reasons.append("matches the animation request")

    if "romantic" in q and "romance" in genres_l:
        reasons.append("matches the romance request")

    if not reasons:
        reasons.append("semantically close to your query")

    return ", ".join(reasons)
