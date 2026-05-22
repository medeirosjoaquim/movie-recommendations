def safe_str(value) -> str:
    if value is None:
        return ""
    text = str(value)
    if text.lower() in {"nan", "none", "null", ""}:
        return ""
    return text.strip()


def build_movie_search_text(row: dict) -> str:
    title = safe_str(row.get("title"))
    original_title = safe_str(row.get("original_title"))
    overview = safe_str(row.get("overview"))
    tagline = safe_str(row.get("tagline"))
    genres = safe_str(row.get("genres"))
    keywords = safe_str(row.get("keywords"))
    language = safe_str(row.get("original_language"))
    release_year = safe_str(row.get("release_year"))
    runtime = safe_str(row.get("runtime"))
    vote_average = safe_str(row.get("vote_average"))

    parts = [
        f"Title: {title}" if title else "",
        f"Original title: {original_title}" if original_title and original_title != title else "",
        f"Tagline: {tagline}" if tagline else "",
        f"Overview: {overview}" if overview else "",
        f"Genres: {genres}" if genres else "",
        f"Keywords: {keywords}" if keywords else "",
        f"Original language: {language}" if language else "",
        f"Release year: {release_year}" if release_year else "",
        f"Runtime minutes: {runtime}" if runtime else "",
        f"Average rating: {vote_average}" if vote_average else "",
    ]

    text = "\n".join(part for part in parts if part)
    return text[:4000]
