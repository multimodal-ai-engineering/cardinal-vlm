"""Card 6: one best shot per month, by quality score."""

import calendar

ORDER = 60


def card(index):
    by_month = {}
    for row in index.dated(index.items()):
        by_month.setdefault(row["captured_at"].month, []).append(row)
    images = []
    for month in sorted(by_month):
        best = index.best_of(by_month[month])
        if best:
            images.append({"path": best["path"], "caption": calendar.month_abbr[month]})
    if not images:
        return {"skip": "no dated still images"}
    return {
        "title": "One photo a month",
        "images": images,
        "note": "Picked by a sharpness and exposure score, not by taste.",
    }
