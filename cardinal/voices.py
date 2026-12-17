"""What the plain-text styles say on screen: the lines over shots and the chapter cards.

One small function per style for each:

    shot line     (shot, caption, act, places) -> the lines over one shot, or []
    chapter line  (act, places) -> the one line on the act's chapter card

    deadpan  "Tuesday. 2:14 PM." / "A dog on a beach."   "Part 3. Dinners."
    nature   "In the evening, a dog on a beach."          "Late summer."
    sports   "Day 34."                                    "Round 2. Dinners."
    travel   "Day 3. Lisbon."                             "Part 2. Lisbon."

The lines only combine what the app already knows: the literal caption, the capture
time, the act's dates and, with --places on, the city. A time that came from the file
date (time_source "mtime") is often a copy date, so no line states a day or a time of
day from it. Cities are city level only and appear only when places are on.
documentary.py decides which shots show their lines (Style.text_every, skip_repeats).
"""

import statistics
from collections import Counter

from cardinal.captions import sentence_case, time_of_day
from cardinal.facts import sole_winner, twelve_hour

TIME_PHRASES = ("in the morning", "in the afternoon", "in the evening", "at night")
# Northern-hemisphere seasons by month: (12, 1, 2) winter, (3, 4, 5) spring, and so on.
SEASONS = ("winter", "spring", "summer", "autumn")
SEASON_PARTS = ("Early ", "", "Late ")  # first, middle and last month of a season


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def is_dated(shot: dict) -> bool:
    return shot.get("time_source") != "mtime"


def timestamp(when) -> str:
    """The capture time as stored (the photo's local time): "Tuesday. 2:14 PM." """
    return f"{when:%A}. {twelve_hour(when.hour, when.minute)}."


def lower_first(text: str) -> str:
    """"A dog" -> "a dog". A word in capitals, such as "TV", keeps its case."""
    if len(text) > 1 and text[1].isupper():
        return text
    return text[:1].lower() + text[1:]


def without_time(caption: str) -> str:
    """"Running races in the morning." -> "Running races". No final period."""
    body = caption.strip().rstrip(".")
    for phrase in TIME_PHRASES:
        if body.lower().endswith(" " + phrase):
            return body[: -len(phrase) - 1]
    return body


def short_city(city: str | None) -> str | None:
    """"Lisbon, Portugal" -> "Lisbon": the city name alone fits one line."""
    return city.split(",")[0].strip() if city else None


def first_day(act):
    """The date of the act's first photo with a capture time, or None."""
    days = [s["captured_at"].date() for s in act.shots if is_dated(s)] if act else []
    return min(days, default=None)


def season(month: int) -> str:
    """3 -> "Early spring", 4 -> "Spring", 2 -> "Late winter"."""
    name = SEASONS[(month % 12) // 3]
    part = SEASON_PARTS[(month % 12) % 3]
    return sentence_case(part + name)


def act_season(act) -> str | None:
    """The season of the act's middle shot, by capture time when there is one."""
    shots = [s for s in act.shots if is_dated(s)] or act.shots
    if not shots:
        return None
    middle = statistics.median_low(s["captured_at"] for s in shots)
    return season(middle.month)


def top_city(act, places: bool) -> str | None:
    """The act's most common city, or None when places are off or two cities tie."""
    if not places:
        return None
    winner = sole_winner(Counter(short_city(s.get("city")) for s in act.shots
                                 if s.get("city")))
    return winner[0] if winner else None


# ---------------------------------------------------------------------------
# Lines over shots
# ---------------------------------------------------------------------------


def deadpan_line(shot: dict, caption: str, act, places: bool) -> list[str]:
    if not caption:
        return []
    return [timestamp(shot["captured_at"]), caption] if is_dated(shot) else [caption]


def nature_line(shot: dict, caption: str, act, places: bool) -> list[str]:
    """A narrator's line: the time of day leads, the caption follows."""
    when = time_of_day(shot)
    body = without_time(caption)
    if not when or not body:
        return [caption] if caption else []
    return [f"{sentence_case(when)}, {lower_first(body)}."]


def sports_line(shot: dict, caption: str, act, places: bool) -> list[str]:
    """The day of the year, as a counter through the season."""
    if not is_dated(shot):
        return []
    return [f"Day {shot['captured_at'].timetuple().tm_yday}."]


def travel_line(shot: dict, caption: str, act, places: bool) -> list[str]:
    """A diary line: days since the act's first photo, then the city when places are on."""
    parts = []
    start = first_day(act)
    if start and is_dated(shot):
        parts.append(f"Day {(shot['captured_at'].date() - start).days + 1}.")
    city = short_city(shot.get("city")) if places else None
    if city:
        parts.append(f"{city}.")
    return [" ".join(parts)] if parts else []


SHOT_LINES = {
    "deadpan": deadpan_line,
    "nature": nature_line,
    "sports": sports_line,
    "travel": travel_line,
}


# ---------------------------------------------------------------------------
# Chapter cards
# ---------------------------------------------------------------------------


def title_line(act) -> str:
    return act.title.strip().rstrip(".")


def deadpan_chapter(act, places: bool) -> str:
    return f"Part {act.number}. {title_line(act)}."


def nature_chapter(act, places: bool) -> str:
    return f"{act_season(act) or title_line(act)}."


def sports_chapter(act, places: bool) -> str:
    return f"Round {act.number}. {title_line(act)}."


def travel_chapter(act, places: bool) -> str:
    return f"Part {act.number}. {top_city(act, places) or title_line(act)}."


CHAPTER_LINES = {
    "deadpan": deadpan_chapter,
    "nature": nature_chapter,
    "sports": sports_chapter,
    "travel": travel_chapter,
}
