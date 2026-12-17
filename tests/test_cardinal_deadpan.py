"""The deadpan film style: still camera, plain text, statistics cards, silence.

All rows and pictures are synthetic. The small renders run at 320x180.
"""

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_cardinal_cards import PARIS, index_home  # noqa: F401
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
    card_index,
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

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def fact_row(
    n: int,
    when: datetime,
    theme: str | None = "the sky",
    media: str = "photo",
    time_source: str = "exif",
    gps=None,
    **extra,
) -> dict:
    return {
        "path": f"/lib/{n:03d}.jpg",
        "captured_at": when,
        "time_source": time_source,
        "media_type": media,
        "theme": theme,
        "quality": 0.5,
        "excluded": False,
        "duplicate_of": None,
        "moment_id": n,
        "gps_lat": gps[0] if gps else None,
        "gps_lon": gps[1] if gps else None,
        **extra,
    }


def index_of(rows: list[dict], places_enabled: bool = False) -> card_index.CardIndex:
    return card_index.CardIndex({2026: rows}, 2026, places_enabled, labels=[])


def settings(style: str, tmp_path: Path, text_over_shots: bool = True) -> film.FilmSettings:
    return film.FilmSettings(
        320,
        180,
        24,
        STYLES[style],
        looks.LOOKS[style],
        False,
        text_over_shots,
        tmp_path / f"look-{style}.cube",
    )


# The style


def test_deadpan_is_registered():
    style = STYLES["deadpan"]
    assert style.still and style.plain_text and style.stat_cards
    assert style.zoom == 1.0 and style.shot_seconds == pytest.approx(4.5)
    assert style.card_background == (0, 0, 0) and style.card_ink == (255, 255, 255)
    assert style.end_line == "Was it a good year?"
    assert "deadpan" in looks.LOOKS
    args = cli.build_parser().parse_args(["documentary", "--style", "deadpan"])
    assert args.style == "deadpan"
    # The other styles keep their camera moves and their end card.
    assert not any(
        STYLES[n].still or STYLES[n].stat_cards for n in ("documentary", "montage", "retro")
    )


# Facts


def test_theme_photos_counts_included_photos_only():
    rows = [fact_row(n, datetime(2026, 5, 1, 9)) for n in range(4)]
    rows.append(fact_row(10, datetime(2026, 5, 1, 9), excluded=True))
    rows.append(fact_row(11, datetime(2026, 5, 1, 9), duplicate_of="/lib/000.jpg"))
    rows.append(fact_row(12, datetime(2026, 5, 1, 9), media="video"))
    index = index_of(rows)
    assert facts.theme_photos(index, "the sky") == "In 2026, you took 4 photos of the sky."
    assert facts.theme_photos(index, "food") is None


def test_videos_fact():
    rows = [
        fact_row(1, datetime(2026, 5, 1, 9), media="video"),
        fact_row(2, datetime(2026, 5, 1, 9)),
    ]
    assert facts.videos(index_of(rows)) == "In 2026, you took 1 video."
    assert facts.videos(index_of(rows[1:])) is None


def test_busiest_month_and_hour():
    rows = [fact_row(n, datetime(2026, 8, 1 + n, 17, 5)) for n in range(3)]
    rows.append(fact_row(5, datetime(2026, 2, 1, 9)))
    # A file-date time is not a capture time: it must not count.
    rows += [fact_row(10 + n, datetime(2026, 2, 2, 9), time_source="mtime") for n in range(5)]
    index = index_of(rows)
    assert facts.busiest_month(index) == (
        "In 2026, you took 3 photos in August, more than in any other month."
    )
    assert facts.busiest_hour(index) == (
        "In 2026, you took 3 photos between 5 PM and 6 PM, more than in any other hour."
    )


def test_ties_and_empty_years_give_no_fact():
    tied = index_of([fact_row(1, datetime(2026, 1, 1, 8)), fact_row(2, datetime(2026, 2, 1, 9))])
    assert facts.busiest_month(tied) is None and facts.busiest_hour(tied) is None
    empty = index_of([])
    assert facts.film_facts(empty, ["the sky", None, "food"]) == [None, None, None]


def test_city_fact_only_with_places():
    rows = [fact_row(n, datetime(2026, 6, 1, 12), gps=PARIS) for n in range(2)]
    assert facts.top_city(index_of(rows)) is None
    assert facts.top_city(index_of(rows, places_enabled=True)) == (
        "In 2026, you took 2 photos in Paris, France."
    )


def test_film_facts_one_per_act_no_repeats_at_most_three():
    rows = [fact_row(n, datetime(2026, 1 + n % 12, 1, 8 + n % 5), "the sky") for n in range(20)]
    rows += [fact_row(100, datetime(2026, 3, 3, 3), media="video")]
    chosen = facts.film_facts(index_of(rows), ["the sky", "the sky", None, "the sky", "snow"])
    assert chosen[0] == "In 2026, you took 20 photos of the sky."
    assert chosen[1] == "In 2026, you took 1 video."  # the theme was used; next general fact
    assert sum(f is not None for f in chosen) <= facts.MAX_STAT_CARDS
    real = [f for f in chosen if f]
    assert len(real) == len(set(real))
    for line in real:
        assert line.startswith("In 2026, you took ") and line.endswith(".")


# Text


def test_timestamp_format():
    assert voices.timestamp(datetime(2026, 12, 8, 14, 14)) == "Tuesday. 2:14 PM."
    assert voices.timestamp(datetime(2026, 12, 9, 0, 5)) == "Wednesday. 12:05 AM."
    assert voices.timestamp(datetime(2026, 12, 10, 12, 0)) == "Thursday. 12:00 PM."
    assert facts.twelve_hour(23) == "11 PM"


def deadpan_shot(n: int) -> dict:
    return {
        "path": f"/lib/{n:03d}.jpg",
        "caption": f"Snow {n}.",
        "media_type": "photo",
        "captured_at": datetime(2026, 1, 1 + n, 9),
        "time_source": "exif",
    }


def shot_segments(count: int) -> list[timeline.Segment]:
    return [timeline.Segment("shot", n, n + 1, shot=deadpan_shot(n)) for n in range(count)]


def test_caption_on_a_deterministic_half_of_shots():
    first = shot_segments(10)
    documentary.set_shot_text(first, STYLES["deadpan"], take=1)
    shown = [bool(s.text["lines"]) for s in first]
    assert sum(shown) == 5
    again = shot_segments(10)
    documentary.set_shot_text(again, STYLES["deadpan"], take=1)
    assert [bool(s.text["lines"]) for s in again] == shown
    other_take = shot_segments(10)
    documentary.set_shot_text(other_take, STYLES["deadpan"], take=2)
    assert [bool(s.text["lines"]) for s in other_take] != shown
    every = shot_segments(10)
    documentary.set_shot_text(every, STYLES["documentary"], take=1)
    assert all(s.text["caption"] for s in every)


def test_overlay_and_cards(tmp_path):
    s = settings("deadpan", tmp_path)
    shot = {
        "captured_at": datetime(2026, 12, 8, 14, 14),
        "time_source": "exif",
        "media_type": "photo",
        "path": "x.jpg",
    }
    quiet = timeline.Segment("shot", 0, 1, shot=shot, text={"lines": []})
    assert film.shot_overlay(quiet, s) is None
    spoken = timeline.Segment("shot", 0, 1, shot=shot, text={"lines": ["Tuesday. 2:14 PM.", "Snow on a roof."]})
    image, (x, y) = film.shot_overlay(spoken, s)
    assert x == 0 and image.width == 320 and 0 < y < 180
    chapter = timeline.Segment("chapter", 0, 1, text={"part": 3, "span": "", "title": "Dinners"})
    assert film.plain_card_line(chapter) == "Part 3. Dinners."
    card = np.asarray(film.card_image(chapter, s))
    assert card[0, 0].tolist() == [0, 0, 0] and card.max() == 255
    end = timeline.Segment("end", 0, 1, text={"title": "Was it a good year?", "lines": []})
    assert film.plain_card_line(end) == "Was it a good year?"


# Timeline


def deadpan_timeline(stat_lines):
    board = storyboard.build(year_rows(), 12, WEIGHTS, 1, 1920, 1.0)
    for act in board.acts:
        act.title = "x"
    grid = beats.fixed_grid(120, 120)
    return timeline.documentary(
        board,
        grid,
        "2026: A Documentary",
        [],
        4.5,
        12,
        3.0,
        1,
        still=True,
        facts=stat_lines,
        end_line="Was it a good year?",
    )


def test_deadpan_timeline():
    segments = deadpan_timeline(["One.", None, "Three.", "Four."])
    kinds = [s.kind for s in segments]
    assert all(s.move == "still" for s in segments if s.kind == "shot")
    stats = [i for i, k in enumerate(kinds) if k == "stat"]
    assert 1 <= len(stats) <= 3
    assert all(kinds[i - 1] == "chapter" for i in stats)  # straight after a chapter card
    assert [segments[i].text["line"] for i in stats] == ["One.", "Three."]  # three acts only
    assert segments[-1].text == {"title": "Was it a good year?", "lines": []}


def test_other_styles_still_move():
    board = storyboard.build(year_rows(), 12, WEIGHTS, 1, 1920, 1.0)
    segments = timeline.documentary(board, beats.fixed_grid(120, 120), "t", ["a?"], 2.0, 12, 3.0, 1)
    assert {s.move for s in segments if s.kind == "shot"} <= set(timeline.MOVES)
    assert "stat" not in {s.kind for s in segments}


# ffmpeg


def test_silence_filter_only_with_stat_cards(tmp_path):
    music = tmp_path / "m.wav"
    deadpan = deadpan_timeline(["One.", "Two.", "Three."])
    quiet = film.silences(deadpan)
    assert len(quiet) == 3
    command = film.encoder_command(
        settings("deadpan", tmp_path), tmp_path / "o.mp4", 60.0, music, 60.0, quiet
    )
    audio = command[command.index("-af") + 1]
    a, b = quiet[0]
    assert f"volume=0:enable='between(t,{a:.3f},{b:.3f})'" in audio
    assert audio.count("volume=0") == 3 and audio.endswith("d=2.5")
    plain = film.encoder_command(
        settings("documentary", tmp_path),
        tmp_path / "o.mp4",
        60.0,
        music,
        60.0,
        film.silences(deadpan_timeline(None)),
    )
    assert "volume" not in plain[plain.index("-af") + 1]


@needs_ffmpeg
def test_render_is_silent_during_stat_cards(tmp_path):
    """Three synthetic pictures and a stat card; the music drops out for the card only."""
    paths = []
    for n, color in enumerate([(200, 80, 40), (40, 160, 90), (60, 90, 200)]):
        path = tmp_path / f"p{n}.jpg"
        Image.new("RGB", (64, 48), color).save(path)
        paths.append(str(path))
    shots = [
        {
            "path": p,
            "media_type": "photo",
            "captured_at": datetime(2026, 5, n + 1, 9),
            "time_source": "exif",
        }
        for n, p in enumerate(paths)
    ]
    segments = [
        timeline.Segment("chapter", 0.0, 1.0, text={"part": 1, "span": "", "title": "Days"}),
        timeline.Segment("stat", 1.0, 3.0, text={"line": "In 2026, you took 3 photos."}),
        timeline.Segment(
            "shot", 3.0, 4.0, shot=shots[0], move="still", text={"lines": ["A red wall."]}
        ),
        timeline.Segment("shot", 4.0, 5.0, shot=shots[1], move="still", text={"lines": []}),
        timeline.Segment("end", 5.0, 6.0, text={"title": "Was it a good year?", "lines": []}),
    ]
    music = click_track(tmp_path / "clicks.wav", 10)
    out = tmp_path / "deadpan.mp4"
    result = film.render_film(segments, settings("deadpan", tmp_path), out, music, 10.0)
    assert result["frames"] == 6 * 24
    assert float(probe(out)["format"]["duration"]) == pytest.approx(6, abs=0.2)
    rate = 8000
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(out),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    pcm = np.frombuffer(raw, np.int16).astype(np.float64)

    def loudness(a, b):
        return np.sqrt(np.mean(pcm[int(a * rate) : int(b * rate)] ** 2))

    assert loudness(1.2, 2.8) < 0.05 * loudness(3.2, 3.4)  # the card is silent
    assert loudness(0.1, 0.9) > 0.5 * loudness(3.2, 3.4)  # before it, the music plays


# End to end


@needs_ffmpeg
def test_deadpan_documentary_and_trailer(film_home, tmp_path):  # noqa: F811
    music = click_track(tmp_path / "clicks.wav")
    assert cli.main(["documentary", "--style", "deadpan", "--music", str(music)]) == 0
    result = documentary.run_film("trailer", style="deadpan")
    assert Path(result["file"]).exists()
    logged = (film_home / "runs" / "film.jsonl").read_text().splitlines()
    doc, trailer = (json.loads(line) for line in logged[-2:])
    assert doc["style"] == "deadpan" and 1 <= doc["stat_cards"] <= 3
    assert trailer["stat_cards"] == 0
    film_file = film_home / "out" / "film" / "2026-documentary.mp4"
    assert float(probe(film_file)["format"]["duration"]) == pytest.approx(
        config.load()["film"]["documentary_seconds"], abs=8
    )
