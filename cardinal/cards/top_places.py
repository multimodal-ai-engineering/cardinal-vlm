"""Card 4: top places, at city level. Off unless the user passes --places."""

from cardinal.places import ATTRIBUTION

ORDER = 40
TOP = 5


def card(index):
    if not index.places_enabled:
        return {"skip": "places are off (pass --places to turn them on)"}
    counts = index.city_counts()
    if not counts:
        return {"skip": "no items with a location near a city"}
    top = counts.most_common(TOP)
    return {
        "title": "Where you took photos",
        "headline": f"{len(counts)} " + ("city" if len(counts) == 1 else "cities"),
        "lines": [f"{city}: {n:,}" for city, n in top],
        "note": f"Nearest city of 15,000 or more people, within 50 km. {ATTRIBUTION}.",
    }
