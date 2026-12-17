"""Facts about the year for the statistics cards of the plain-text styles.

Each fact is one sentence, such as "In 2026, you took 212 photos of the sky.", counted
from the index (card_index.CardIndex): included items only, duplicates left out. A
fact that cannot be counted, or would not be true as written, is None and the card is
skipped. Ties for "the most" are skipped for that reason. Ties for a record (the
longest streak, the most photos in one day) are skipped too: a record belongs to one
run or one day.

The counts are the same in every style; the wording is not. A count is a Fact, and one
small function per voice turns it into a sentence:
    plain   "In 2026, you took 212 photos of the sky."            (deadpan, travel)
    nature  "This year, 212 photos of the sky were recorded."
    sports  "Season total: 212 photos of the sky."
The sports records and the travel city count have one wording each.

No fact counts or names people. A city appears only when places are on, and then
at city level from the index.
"""

from collections import Counter
from dataclasses import dataclass
from datetime import timedelta

MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
MAX_STAT_CARDS = 3
ONE_DAY = timedelta(days=1)


def twelve_hour(hour: int, minute: int | None = None) -> str:
    """15 -> "3 PM"; 15, 7 -> "3:07 PM"."""
    clock = str(hour % 12 or 12) if minute is None else f"{hour % 12 or 12}:{minute:02d}"
    return f"{clock} {'AM' if hour < 12 else 'PM'}"


def plural(count: int, word: str) -> str:
    return f"{count:,} {word}" if count == 1 else f"{count:,} {word}s"


def sole_winner(counts: Counter):
    """The key with the highest count, or None when two keys share it."""
    top = counts.most_common(2)
    if not top or (len(top) == 2 and top[0][1] == top[1][1]):
        return None
    return top[0]


# ---------------------------------------------------------------------------
# Wording
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fact:
    year: int
    count: int
    noun: str  # "photo" or "video"
    what: str = ""  # straight after the count: " of the sky"
    rest: str = ""  # at the end: " in August, more than in any other month"


def plain(fact: Fact) -> str:
    return f"In {fact.year}, you took {plural(fact.count, fact.noun)}{fact.what}{fact.rest}."


def nature(fact: Fact) -> str:
    verb = "was" if fact.count == 1 else "were"
    return f"This year, {plural(fact.count, fact.noun)}{fact.what} {verb} recorded{fact.rest}."


def sports(fact: Fact) -> str:
    return f"Season total: {plural(fact.count, fact.noun)}{fact.what}{fact.rest}."


# ---------------------------------------------------------------------------
# One function per fact
# ---------------------------------------------------------------------------


def theme_photos(index, theme: str, say=plain) -> str | None:
    count = sum(1 for r in index.photos() if r["theme"] == theme)
    if not count:
        return None
    return say(Fact(index.year, count, "photo", what=f" of {theme}"))


def videos(index, say=plain) -> str | None:
    count = sum(1 for r in index.items() if r["media_type"] == "video")
    if not count:
        return None
    return say(Fact(index.year, count, "video"))


def busiest_month(index, say=plain) -> str | None:
    # Only capture times from metadata: a file's mtime is often a copy date.
    counts = Counter(r["captured_at"].month for r in index.dated(index.photos()))
    winner = sole_winner(counts)
    if winner is None or len(counts) < 2:
        return None
    month, count = winner
    return say(Fact(index.year, count, "photo",
                    rest=f" in {MONTHS[month - 1]}, more than in any other month"))


def busiest_hour(index, say=plain) -> str | None:
    counts = Counter(r["captured_at"].hour for r in index.dated(index.photos()))
    winner = sole_winner(counts)
    if winner is None or len(counts) < 2:
        return None
    hour, count = winner
    span = f"{twelve_hour(hour)} and {twelve_hour((hour + 1) % 24)}"
    return say(Fact(index.year, count, "photo",
                    rest=f" between {span}, more than in any other hour"))


def top_city(index, say=plain) -> str | None:
    if not index.places_enabled:
        return None
    winner = sole_winner(Counter(r["city"] for r in index.photos() if r["city"]))
    if winner is None:
        return None
    city, count = winner
    return say(Fact(index.year, count, "photo", rest=f" in {city}"))


def streaks(days: list) -> list[int]:
    """Sorted distinct dates -> the length of each run of consecutive days."""
    runs = []
    for i, day in enumerate(days):
        if i and day - days[i - 1] == ONE_DAY:
            runs[-1] += 1
        else:
            runs.append(1)
    return runs


def longest_streak(index) -> str | None:
    """Sports: the longest run of consecutive days with at least one photo."""
    days = sorted({r["captured_at"].date() for r in index.dated(index.photos())})
    runs = streaks(days)
    best = max(runs, default=0)
    if best < 2 or runs.count(best) > 1:
        return None
    return f"Longest streak: {best} days in a row."


def personal_best(index) -> str | None:
    """Sports: the most photos taken on one day."""
    counts = Counter(r["captured_at"].date() for r in index.dated(index.photos()))
    winner = sole_winner(counts)
    if winner is None or len(counts) < 2:
        return None
    return f"Personal best: {plural(winner[1], 'photo')} in one day."


def city_count(index) -> str | None:
    """Travel: how many cities the year's photos were taken in. City level only."""
    if not index.places_enabled:
        return None
    cities = {r["city"] for r in index.photos() if r["city"]}
    if len(cities) < 2:
        return None
    return f"You took photos in {len(cities)} cities."


# ---------------------------------------------------------------------------
# Choosing the cards
# ---------------------------------------------------------------------------


def film_facts(index, act_themes: list[str | None], say=plain,
               first: tuple = ()) -> list[str | None]:
    """One fact or None per act, at most MAX_STAT_CARDS facts, none repeated.

    Facts in `first` (a style's own records) come first, one per act. After them, an
    act gets a count of its most common theme when it has one; otherwise, or when an
    earlier act already used that theme, the next general fact.
    """
    leading = [f for f in first if f]
    general = [f for f in (videos(index, say), busiest_month(index, say),
                           busiest_hour(index, say), top_city(index, say)) if f]
    chosen: list[str | None] = []
    for theme in act_themes:
        fact = leading.pop(0) if leading else None
        if fact is None and theme:
            fact = theme_photos(index, theme, say)
        if fact is None or fact in chosen:
            fact = general.pop(0) if general else None
        if sum(f is not None for f in chosen) >= MAX_STAT_CARDS:
            fact = None
        chosen.append(fact)
    return chosen


def style_facts(style: str, index, act_themes: list[str | None]) -> list[str | None]:
    """film_facts with the wording and the records of one style."""
    if style == "nature":
        return film_facts(index, act_themes, say=nature)
    if style == "sports":
        return film_facts(index, act_themes, say=sports,
                          first=(longest_streak(index), personal_best(index)))
    if style == "travel":
        return film_facts(index, act_themes, first=(city_count(index),))
    return film_facts(index, act_themes)
