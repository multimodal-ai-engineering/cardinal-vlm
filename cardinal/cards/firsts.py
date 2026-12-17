"""Card 5: firsts compared with the previous year. Skipped without previous-year data."""

ORDER = 50
TOP = 5


def card(index):
    last = index.year - 1
    if not index.has_year(last):
        return {"skip": f"no index for {last}"}
    this_themes, last_themes = index.theme_counts(), index.theme_counts(last)
    new_themes = [(n, c) for n, c in this_themes.most_common() if n not in last_themes]
    lines = [f"First year you photographed {name}: {count:,} times"
             for name, count in new_themes[:TOP]]
    if index.places_enabled:
        new_cities = set(index.city_counts()) - set(index.city_counts(last))
        lines.append(f"Cities not in your {last} photos: {len(new_cities)}")
    now, before = len(index.items()), len(index.items(last))
    change = f"{(now - before) / before:+.0%}" if before else "n/a"
    return {
        "title": f"Firsts in {index.year}",
        "headline": f"{change} photos and videos vs {last}",
        "lines": lines or [f"No themes that were missing in {last}"],
        "note": f"{now:,} items in {index.year}, {before:,} in {last}.",
    }
