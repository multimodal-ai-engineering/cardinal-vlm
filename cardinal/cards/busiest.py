"""Card 2: the busiest month and the busiest day, counted in moments.

A burst of 30 shots in one minute is one moment, so it cannot make a day the
busiest on its own.
"""

import calendar
from collections import Counter

from cardinal.moments import load_config

ORDER = 20


def card(index):
    dated = index.dated(index.items())
    if not dated:
        return {"skip": "no items with a capture time in their metadata"}
    moments = index.moments(dated)
    months = Counter(r["captured_at"].month for r in moments)
    days = Counter(r["captured_at"].date() for r in moments)
    month, month_count = months.most_common(1)[0]
    day, day_count = days.most_common(1)[0]
    undated = len(index.items()) - len(dated)
    window = load_config()["moments"]["window_s"]
    return {
        "title": "Your busiest times",
        "headline": calendar.month_name[month],
        "lines": [
            f"{month_count:,} moments in {calendar.month_name[month]}",
            f"Busiest day: {day:%A, %B} {day.day}, with {day_count:,} moments",
        ],
        "note": (f"Counted in moments: similar shots taken within {window} seconds of each"
                 " other count once, and duplicates are not counted. Items without a capture"
                 f" time in their metadata are left out ({undated} of {len(index.items())})."),
    }
