import re


def parse_query_filters(query: str) -> dict:
    q = query.lower()
    filters = {}

    under_minutes = re.search(r"under\s+(\d{2,3})\s*(minutes|min)?", q)
    if under_minutes:
        filters["max_runtime"] = int(under_minutes.group(1))

    over_hours = re.search(r"over\s+(\d+)\s*hours?", q)
    if over_hours:
        filters["min_runtime"] = int(over_hours.group(1)) * 60

    after_year = re.search(r"after\s+(19\d{2}|20\d{2})", q)
    if after_year:
        filters["min_year"] = int(after_year.group(1))

    before_year = re.search(r"before\s+(19\d{2}|20\d{2})", q)
    if before_year:
        filters["max_year"] = int(before_year.group(1)) - 1

    genres_exclude = []
    exclude_terms = []

    if "not horror" in q:
        genres_exclude.append("horror")

    if "not depressing" in q:
        exclude_terms.extend(["depressing", "bleak", "suicide", "grief"])

    if "not superhero" in q or "no superheroes" in q:
        exclude_terms.extend(["superhero", "marvel", "dc comics"])

    if "not too obscure" in q:
        filters["min_vote_count"] = 200

    if genres_exclude:
        filters["genres_exclude"] = genres_exclude

    if exclude_terms:
        filters["exclude_terms"] = exclude_terms

    return filters
