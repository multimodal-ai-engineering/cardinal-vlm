"""Card 7: questions drawn from the year's data. Questions only, no advice."""

import calendar
from collections import Counter

ORDER = 70


def card(index):
    dated = index.dated(index.items())
    if not dated:
        return {"skip": "no dated items"}
    # Busiest by moments, like the busiest card; quietest by photos.
    busiest = Counter(r["captured_at"].month for r in index.moments(dated)).most_common(1)[0][0]
    months = Counter(r["captured_at"].month for r in dated)
    quietest = min(range(1, 13), key=lambda m: (months.get(m, 0), m))
    first = min(dated, key=lambda r: r["captured_at"])["captured_at"]
    questions = [
        f"What happened in {calendar.month_name[busiest]}, your busiest month?",
        (f"{calendar.month_name[quietest]} had {months.get(quietest, 0)} photos."
         " What filled that month instead?"),
        f"Your first photo of the year is from {first:%B} {first.day}. What do you remember?",
    ]
    themes = index.theme_counts().most_common(1)
    if themes:
        name, count = themes[0]
        questions.append(f"You photographed {name} {count} times. What kept drawing you back?")
    return {"title": "Questions for you", "lines": questions}
