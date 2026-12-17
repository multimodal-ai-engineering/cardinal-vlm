"""Turn a storyboard into timed segments whose cuts fall on beats.

A segment is a title card, a chapter card, a statistics card, a shot or the end card. Each one starts
on a beat and lasts a whole number of beats, so every cut lands on a beat of the
music (or of the fixed tempo when there is none).

Documentary: title card, then per act a chapter card and its shots, then the end
card with the reflection questions. The plain-text styles (deadpan, nature, sports,
travel) put a statistics card (a fact about the year, from facts.py) after some
chapter cards and end on one line. Trailer: the documentary's best-scoring shots in
time order, cut faster, then the title card. It has no statistics cards. Same take,
so the trailer always matches its documentary.

Each shot also gets a camera move for the Ken Burns effect (push in, pull out, or
a pan left or right), drawn from the style's moves by a generator seeded by the take
and the shot's position, so a take always moves the same way. A still style holds
the camera.
"""

from dataclasses import dataclass, field

import numpy as np

TITLE_SECONDS = 4.0
CHAPTER_SECONDS = 3.0
END_SECONDS = 9.0
STAT_SECONDS = 4.0
MOVES = ("in", "out", "left", "right")
# Shots may stretch up to this factor when the library is too small to fill the film.
MAX_STRETCH = 2.0


@dataclass
class Segment:
    kind: str  # "title", "chapter", "stat", "shot" or "end"
    start: float
    end: float
    text: dict = field(default_factory=dict)
    shot: dict | None = None
    move: str = "in"  # one of MOVES, or "still"
    clip_start: float = 0.0  # videos: where in the clip the segment starts

    @property
    def seconds(self) -> float:
        return self.end - self.start


class Cursor:
    """Walks the beat grid; each segment takes whole beats."""

    def __init__(self, grid):
        self.grid = grid
        self.beat = 0

    def take(self, seconds: float) -> tuple[float, float]:
        beats = self.grid.beats_for(seconds)
        start = self.time_at(self.beat)
        self.beat += beats
        return start, self.time_at(self.beat)

    def time_at(self, beat: int) -> float:
        # The title, chapter and end cards have fixed lengths, so a short film
        # or a short music track can run past the last detected beat. Past the
        # end, beats continue at the median interval instead of crashing.
        times = self.grid.times
        if beat < len(times):
            return float(times[beat])
        return float(times[-1]) + (beat - len(times) + 1) * self.grid.interval


def plan_shot_count(target_seconds: float, shot_seconds: float, acts: int = 3,
                    stat_cards: int = 0) -> int:
    cards = TITLE_SECONDS + acts * CHAPTER_SECONDS + stat_cards * STAT_SECONDS + END_SECONDS
    return max(1, int((target_seconds - cards) // shot_seconds))


def shows_text(take: int, position: int, every: int = 2) -> bool:
    """Plain-text styles: text on one shot in `every`. Which ones depends on the take."""
    return (take + position) % every == every - 1


def shot_segment(cursor: Cursor, shot: dict, seconds: float, max_video_s: float,
                 rng, still: bool = False, moves: tuple = MOVES) -> Segment:
    if shot["media_type"] == "video":
        seconds = min(seconds, max_video_s, shot.get("duration_s") or seconds)
    start, end = cursor.take(seconds)
    move = "still" if still else moves[int(rng.integers(len(moves)))]
    segment = Segment("shot", start, end, shot=shot, move=move)
    if shot["media_type"] == "video":
        duration = shot.get("duration_s") or 0.0
        segment.clip_start = max(0.0, duration / 2 - (end - start) / 2)
    return segment


def documentary(board, grid, title: str, questions: list[str], shot_seconds: float,
                planned_shots: int, max_video_s: float, take: int, still: bool = False,
                facts: list[str | None] | None = None, end_line: str = "",
                moves: tuple = MOVES) -> list[Segment]:
    """facts: one statistics line or None per act. end_line replaces the questions."""
    shots = board.shots()
    stretch = 1.0
    if shots and len(shots) < planned_shots:
        stretch = min(MAX_STRETCH, planned_shots / len(shots))
    cursor = Cursor(grid)
    rng = np.random.default_rng([take, 7])
    segments = [Segment("title", *cursor.take(TITLE_SECONDS), text={"title": title})]
    facts = facts or []
    for i, act in enumerate(board.acts):
        segments.append(Segment("chapter", *cursor.take(CHAPTER_SECONDS),
                                text={"part": act.number, "span": act.span, "title": act.title}))
        if i < len(facts) and facts[i]:
            segments.append(Segment("stat", *cursor.take(STAT_SECONDS),
                                    text={"line": facts[i]}))
        for shot in act.shots:
            segments.append(shot_segment(cursor, shot, shot_seconds * stretch, max_video_s, rng,
                                         still, moves))
    end_text = ({"title": end_line, "lines": []} if end_line
                else {"title": "Questions for you", "lines": questions[:3]})
    segments.append(Segment("end", *cursor.take(END_SECONDS), text=end_text))
    return segments


def trailer(board, explain: list[dict], grid, title: str, target_seconds: float,
            shot_seconds: float, max_video_s: float, take: int,
            still: bool = False, moves: tuple = MOVES) -> list[Segment]:
    finals = {e["path"]: e["final"] for e in explain if e["picked"]}
    shots = board.shots()
    count = max(1, int((target_seconds - TITLE_SECONDS) // shot_seconds))
    best = sorted(shots, key=lambda s: (-finals.get(s["path"], 0.0), s["path"]))[:count]
    chosen = sorted(best, key=lambda s: (s["captured_at"], s["path"]))
    cursor = Cursor(grid)
    rng = np.random.default_rng([take, 8])
    segments = [shot_segment(cursor, shot, shot_seconds, max_video_s, rng, still, moves)
                for shot in chosen]
    segments.append(Segment("title", *cursor.take(TITLE_SECONDS), text={"title": title}))
    return segments
