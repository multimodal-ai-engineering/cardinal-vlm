"""Example custom card: outdoor hours vs screen hours, as a rough proxy.

Outdoor hours: clock hours (a date plus an hour of the day) with at least one photo
in an outdoor theme (kind "outdoor" in labels.txt). Screen hours: clock hours with at
least one excluded screenshot. Both count hours in which you took a picture, not time
spent outside or on a screen. The card says so.
"""

ORDER = 210


def _clock_hours(rows) -> set:
    return {(r["captured_at"].date(), r["captured_at"].hour) for r in rows}


def card(index):
    outdoor = [r for r in index.items() if r["theme"] and index.label_kind(r["theme"]) == "outdoor"]
    outdoor_hours = _clock_hours(index.dated(outdoor))
    screen_hours = _clock_hours(index.dated(index.excluded(reason="screenshot")))
    if not outdoor_hours and not screen_hours:
        return {"skip": "no dated outdoor photos or screenshots"}
    return {
        "title": "Outside vs on a screen",
        "headline": f"{len(outdoor_hours)} vs {len(screen_hours)}",
        "lines": [
            f"{len(outdoor_hours)} hours with an outdoor photo",
            f"{len(screen_hours)} hours with a screenshot",
        ],
        "note": ("A rough proxy. Each number counts clock hours in which you took at least"
                 " one outdoor photo or one screenshot. It does not measure time spent"
                 " outside or on a screen."),
    }
