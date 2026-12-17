"""The nature, sports and travel film styles: voices, seasons, records, places, renders.

All rows and pictures are synthetic. The small renders run at 320x180.
"""

import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_cardinal_cards import PARIS, index_home  # noqa: F401
from test_cardinal_deadpan import fact_row, index_of, needs_ffmpeg, settings
from test_cardinal_film import (  # noqa: F401
    WEIGHTS,
    click_track,
    film_home,
    probe,
    small_film,
    year_rows,
)

from cardinal import (
    beats,
    cli,
    config,
    documentary,
    facts,
    film,
    looks,
    storyboard,
    timeline,
    voices,
)
from cardinal.styles import STYLES

GENRES = ("nature", "sports", "travel")
ZOOMS = {"in", "out"}
PANS = {"left", "right"}


def shot(when: datetime, caption: str = "A dog on a beach.", time_source: str = "exif",
         city: str | None = None, n: int = 0) -> dict:
    return {"path": f"/lib/{n:03d}.jpg", "media_type": "photo", "captured_at": when,
            "time_source": time_source, "caption": caption, "city": city}


def act_of(shots: list[dict], number: int = 2, title: str = "Dinners") -> storyboard.Act:
    return storyboard.Act(number, "", shots, shots=shots, title=title)


# The styles


@pytest.mark.parametrize("name", GENRES)
def test_style_is_registered(name):
    style = STYLES[name]
    assert style.plain_text and style.stat_cards and not style.still
    assert not style.silent_stats  # the music keeps playing over statistics cards
    assert name in looks.LOOKS and name in voices.SHOT_LINES and name in voices.CHAPTER_LINES
    assert cli.build_parser().parse_args(["documentary", "--style", name]).style == name
    assert cli.build_parser().parse_args(["trailer", "--style", name]).style == name


def test_style_numbers():
    nature, sports, travel = (STYLES[n] for n in GENRES)
    assert nature.shot_seconds == pytest.approx(4.2) and nature.zoom == pytest.approx(1.06)
    assert sports.shot_seconds == pytest.approx(1.6) and sports.zoom == pytest.approx(1.18)
    assert travel.shot_seconds == pytest.approx(3.0)
    assert sum(m in PANS for m in travel.moves) > sum(m in ZOOMS for m in travel.moves)
    assert nature.end_line == "And so the year turns."
    assert sports.end_line == "See you next season."
    assert travel.end_line == "Home again."
    assert STYLES["deadpan"].silent_stats


def test_nature_look_is_warm():
    gray = np.full((1, 3), 0.6)
    r, _, b = looks.apply_look(gray, looks.LOOKS["nature"])[0]
    assert r > b


# Seasons


@pytest.mark.parametrize("month, name", [
    (12, "Early winter"), (1, "Winter"), (2, "Late winter"),
    (3, "Early spring"), (4, "Spring"), (5, "Late spring"),
    (6, "Early summer"), (7, "Summer"), (8, "Late summer"),
    (9, "Early autumn"), (10, "Autumn"), (11, "Late autumn"),
])
def test_season_names(month, name):
    assert voices.season(month) == name


def test_act_season_at_the_boundary():
    feb = act_of([shot(datetime(2026, 2, 28, 23, 59))])
    mar = act_of([shot(datetime(2026, 3, 1, 0, 0))])
    assert voices.nature_chapter(feb, False) == "Late winter."
    assert voices.nature_chapter(mar, False) == "Early spring."
    # The middle shot decides; file-date times count only when there is nothing else.
    mixed = act_of([shot(datetime(2026, 8, 2, 9)), shot(datetime(2026, 8, 20, 9)),
                    shot(datetime(2026, 1, 5, 9), time_source="mtime"),
                    shot(datetime(2026, 1, 6, 9), time_source="mtime")])
    assert voices.nature_chapter(mixed, False) == "Late summer."
    undated = act_of([shot(datetime(2026, 4, 5, 9), time_source="mtime")])
    assert voices.nature_chapter(undated, False) == "Spring."
    assert voices.nature_chapter(act_of([]), False) == "Dinners."


# Voices


def test_nature_line():
    evening = datetime(2026, 7, 4, 19)
    assert voices.nature_line(shot(evening), "A dog on a beach.", None, False) == [
        "In the evening, a dog on a beach."]
    # A zero-shot caption already names the time of day: it is said once, first.
    assert voices.nature_line(shot(datetime(2026, 4, 12, 8)), "Running races in the morning.",
                              None, False) == ["In the morning, running races."]
    assert voices.nature_line(shot(datetime(2026, 1, 1, 23)), "TV on a shelf.", None,
                              False) == ["At night, TV on a shelf."]
    # A file-date time says nothing about the time of day: the caption alone.
    assert voices.nature_line(shot(evening, time_source="mtime"), "A dog on a beach.", None,
                              False) == ["A dog on a beach."]
    assert voices.nature_line(shot(evening), "", None, False) == []


def test_sports_line():
    assert voices.sports_line(shot(datetime(2026, 2, 3, 10)), "", None, False) == ["Day 34."]
    assert voices.sports_line(shot(datetime(2026, 12, 31, 10)), "", None, False) == ["Day 365."]
    assert voices.sports_line(shot(datetime(2026, 2, 3), time_source="mtime"), "", None,
                              False) == []


def test_travel_line_with_and_without_places():
    first = shot(datetime(2026, 6, 1, 18), city="Lisbon, Portugal", n=1)
    third = shot(datetime(2026, 6, 3, 9), city="Lisbon, Portugal", n=2)
    act = act_of([third, first])  # a later take may order shots by theme, not time
    assert voices.travel_line(first, "", act, True) == ["Day 1. Lisbon."]
    assert voices.travel_line(third, "", act, True) == ["Day 3. Lisbon."]
    assert voices.travel_line(third, "", act, False) == ["Day 3."]
    undated = shot(datetime(2026, 6, 9), time_source="mtime", city="Lisbon, Portugal", n=3)
    assert voices.travel_line(undated, "", act, True) == ["Lisbon."]
    assert voices.travel_line(undated, "", act, False) == []
    assert voices.travel_line(shot(datetime(2026, 6, 2)), "", None, False) == []


def test_chapter_lines():
    lisbon = [shot(datetime(2026, 6, d), city="Lisbon, Portugal", n=d) for d in (1, 2)]
    porto = [shot(datetime(2026, 6, 5), city="Porto, Portugal", n=9)]
    act = act_of(lisbon + porto)
    assert voices.sports_chapter(act, False) == "Round 2. Dinners."
    assert voices.travel_chapter(act, True) == "Part 2. Lisbon."
    assert voices.travel_chapter(act, False) == "Part 2. Dinners."
    tied = act_of(lisbon[:1] + porto)
    assert voices.travel_chapter(tied, True) == "Part 2. Dinners."
    assert voices.deadpan_chapter(act_of([], title="Dinners."), False) == "Part 2. Dinners."


def test_set_shot_text_travel_shows_changes_only():
    days = [1, 1, 2, 2, 2, 4]
    shots = [shot(datetime(2026, 6, d, 9 + i), city="Lisbon, Portugal", n=i)
             for i, d in enumerate(days)]
    act = act_of(shots, number=1)

    def lines(places: bool) -> list:
        segments = [timeline.Segment("shot", i, i + 1, shot=s) for i, s in enumerate(shots)]
        documentary.set_shot_text(segments, STYLES["travel"], 1, [act], places)
        return [s.text["lines"] for s in segments]

    assert lines(True) == [["Day 1. Lisbon."], [], ["Day 2. Lisbon."], [], [],
                           ["Day 4. Lisbon."]]
    off = lines(False)
    assert off == [["Day 1."], [], ["Day 2."], [], [], ["Day 4."]]
    assert not any("Lisbon" in line for group in off for line in group)


def test_set_shot_text_sports_on_one_shot_in_three():
    shots = [shot(datetime(2026, 3, 1 + i, 10), n=i) for i in range(9)]
    segments = [timeline.Segment("shot", i, i + 1, shot=s) for i, s in enumerate(shots)]
    documentary.set_shot_text(segments, STYLES["sports"], 1, [act_of(shots)])
    shown = [s.text["lines"] for s in segments if s.text["lines"]]
    assert len(shown) == 3 and all(line[0].startswith("Day ") for line in shown)


def test_chapter_card_lines(tmp_path):
    shots = [shot(datetime(2026, 8, 20, 9))]
    act = act_of(shots, number=1)
    for name, expected in [("nature", "Late summer."), ("sports", "Round 1. Dinners."),
                           ("travel", "Part 1. Dinners.")]:
        segments = [timeline.Segment("chapter", 0, 1,
                                     text={"part": 1, "span": "", "title": "Dinners"})]
        documentary.set_chapter_lines(segments, STYLES[name], [act])
        assert film.plain_card_line(segments[0]) == expected
        card = np.asarray(film.card_image(segments[0], settings(name, tmp_path)))
        assert card[0, 0].tolist() == list(STYLES[name].card_background)


# Facts


def dated_rows(days: list[int], month: int = 5) -> list[dict]:
    return [fact_row(n, datetime(2026, month, d, 9)) for n, d in enumerate(days)]


def test_longest_streak():
    # 1-2-3 is a run of three; 10-11 a run of two; 20 stands alone.
    rows = dated_rows([1, 2, 2, 3, 10, 11, 20])
    assert facts.longest_streak(index_of(rows)) == "Longest streak: 3 days in a row."
    tied = dated_rows([1, 2, 5, 6])
    assert facts.longest_streak(index_of(tied)) is None
    assert facts.longest_streak(index_of(dated_rows([1, 3, 5]))) is None  # gaps only
    assert facts.longest_streak(index_of([])) is None
    # File-date times do not make a streak.
    copied = [fact_row(50 + d, datetime(2026, 7, d, 9), time_source="mtime") for d in range(1, 9)]
    assert facts.longest_streak(index_of(rows + copied)) == "Longest streak: 3 days in a row."


def test_personal_best():
    rows = dated_rows([4, 4, 4, 9, 12])
    assert facts.personal_best(index_of(rows)) == "Personal best: 3 photos in one day."
    assert facts.personal_best(index_of(dated_rows([4, 4, 9, 9]))) is None  # a tie
    assert facts.personal_best(index_of(dated_rows([4, 4]))) is None  # only one day
    assert facts.personal_best(index_of([])) is None


def test_fact_wording_per_voice():
    rows = dated_rows([1, 2, 3, 4]) + [fact_row(9, datetime(2026, 5, 1, 9), media="video")]
    index = index_of(rows)
    assert facts.theme_photos(index, "the sky", facts.nature) == (
        "This year, 4 photos of the sky were recorded.")
    assert facts.videos(index, facts.nature) == "This year, 1 video was recorded."
    assert facts.theme_photos(index, "the sky", facts.sports) == (
        "Season total: 4 photos of the sky.")
    assert facts.theme_photos(index, "the sky") == "In 2026, you took 4 photos of the sky."


def test_city_count_only_with_places():
    rows = [fact_row(1, datetime(2026, 6, 1, 12), gps=PARIS),
            fact_row(2, datetime(2026, 6, 2, 12), gps=(38.72, -9.14))]
    assert facts.city_count(index_of(rows)) is None
    assert facts.city_count(index_of(rows, places_enabled=True)) == (
        "You took photos in 2 cities.")
    assert facts.city_count(index_of(rows[:1], places_enabled=True)) is None


def test_style_facts():
    rows = dated_rows([1, 2, 3, 3, 3, 8])
    sports = facts.style_facts("sports", index_of(rows), ["the sky", None, None])
    assert sports[:2] == ["Longest streak: 3 days in a row.",
                          "Personal best: 3 photos in one day."]
    nature = facts.style_facts("nature", index_of(rows), ["the sky", None, None])
    assert nature[0] == "This year, 6 photos of the sky were recorded."
    travel = facts.style_facts("travel", index_of(rows), ["the sky"])
    assert travel == ["In 2026, you took 6 photos of the sky."]  # places off: no city count
    for chosen in (sports, nature):
        assert sum(f is not None for f in chosen) <= facts.MAX_STAT_CARDS
        assert not any("Lisbon" in (f or "") for f in chosen)


# Timeline


def style_timeline(name: str, stat_lines):
    style = STYLES[name]
    board = storyboard.build(year_rows(), 30, WEIGHTS, 1, 1920, 1.0)
    for act in board.acts:
        act.title = "x"
    grid = beats.fixed_grid(120, 120)
    return timeline.documentary(board, grid, "2026: A Documentary", [], style.shot_seconds, 30,
                                3.0, 1, still=style.still, facts=stat_lines,
                                end_line=style.end_line, moves=style.moves), board


@pytest.mark.parametrize("name", GENRES)
def test_timeline_per_style(name):
    style = STYLES[name]
    segments, board = style_timeline(name, ["One.", None, "Three."])
    moves = [s.move for s in segments if s.kind == "shot"]
    assert set(moves) <= set(style.moves) and "still" not in moves
    kinds = [s.kind for s in segments]
    assert [segments[i].text["line"] for i, k in enumerate(kinds) if k == "stat"] == [
        "One.", "Three."]
    assert segments[-1].text == {"title": style.end_line, "lines": []}
    trailer = timeline.trailer(board, board.explain, beats.fixed_grid(120, 30), "t", 30,
                               style.shot_seconds * 0.55, 3.0, 1, moves=style.moves)
    assert "stat" not in {s.kind for s in trailer}


def test_travel_mostly_pans():
    segments, _ = style_timeline("travel", None)
    moves = [s.move for s in segments if s.kind == "shot"]
    assert sum(m in PANS for m in moves) > sum(m in ZOOMS for m in moves)


# Renders


@needs_ffmpeg
@pytest.mark.parametrize("name", GENRES)
def test_tiny_render_keeps_music_over_stat_cards(name, tmp_path):
    """Two synthetic pictures and a stat card; the music plays all the way through."""
    shots = []
    for n, color in enumerate([(200, 80, 40), (40, 160, 90)]):
        path = tmp_path / f"p{n}.jpg"
        Image.new("RGB", (64, 48), color).save(path)
        shots.append({"path": str(path), "media_type": "photo",
                      "captured_at": datetime(2026, 5, n + 1, 9), "time_source": "exif"})
    style = STYLES[name]
    segments = [
        timeline.Segment("chapter", 0.0, 1.0,
                         text={"part": 1, "span": "", "title": "Days", "line": "Spring."}),
        timeline.Segment("stat", 1.0, 3.0, text={"line": "This year, 2 photos were recorded."}),
        timeline.Segment("shot", 3.0, 4.0, shot=shots[0], move=style.moves[0],
                         text={"lines": ["Day 1."]}),
        timeline.Segment("shot", 4.0, 5.0, shot=shots[1], move=style.moves[-1],
                         text={"lines": []}),
        timeline.Segment("end", 5.0, 6.0, text={"title": style.end_line, "lines": []}),
    ]
    music = click_track(tmp_path / "clicks.wav", 10)
    out = tmp_path / f"{name}.mp4"
    result = film.render_film(segments, settings(name, tmp_path), out, music, 10.0)
    assert result["frames"] == 6 * 24
    assert float(probe(out)["format"]["duration"]) == pytest.approx(6, abs=0.2)
    rate = 8000
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-vn", "-ac", "1", "-ar",
                          str(rate), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    pcm = np.frombuffer(raw, np.int16).astype(np.float64)

    def loudness(a, b):
        return np.sqrt(np.mean(pcm[int(a * rate):int(b * rate)] ** 2))

    assert loudness(1.2, 2.8) > 0.5 * loudness(3.2, 4.8)  # not silent over the card


@needs_ffmpeg
@pytest.mark.parametrize("name", GENRES)
def test_documentary_and_trailer(name, film_home, tmp_path):  # noqa: F811
    music = click_track(tmp_path / "clicks.wav")
    options = ["--places"] if name == "travel" else []
    assert cli.main(["documentary", "--style", name, "--music", str(music), *options]) == 0
    result = documentary.run_film("trailer", style=name, places_enabled=bool(options))
    assert Path(result["file"]).exists()
    logged = (film_home / "runs" / "film.jsonl").read_text().splitlines()
    doc, trailer = (json.loads(line) for line in logged[-2:])
    assert doc["style"] == name and 1 <= doc["stat_cards"] <= 3
    assert trailer["stat_cards"] == 0
    film_file = film_home / "out" / "film" / "2026-documentary.mp4"
    assert float(probe(film_file)["format"]["duration"]) == pytest.approx(
        config.load()["film"]["documentary_seconds"], abs=8)
