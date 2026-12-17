"""Example custom card: race days, from a theme query plus dates.

A race day is a day with at least MIN_PHOTOS photos in a race theme.
"""

from collections import Counter

ORDER = 200
RACE_THEMES = {"running races"}
MIN_PHOTOS = 3


def card(index):
    per_day = Counter(r["captured_at"].date() for r in index.dated(index.in_theme(RACE_THEMES)))
    days = sorted(day for day, n in per_day.items() if n >= MIN_PHOTOS)
    if not days:
        return {"skip": "no race days found"}
    best = index.best_of([r for r in index.in_theme(RACE_THEMES)
                          if r["captured_at"].date() in days])
    return {
        "title": "Race days",
        "headline": f"{len(days)} race day" + ("" if len(days) == 1 else "s"),
        "lines": [f"{day:%B} {day.day}: {per_day[day]} photos" for day in days[:6]],
        "images": [{"path": best["path"], "caption": ""}] if best else [],
        "note": f"A race day has {MIN_PHOTOS} or more photos in the theme 'running races'.",
    }
