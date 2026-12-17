"""The documentary, the trailer and their parts, on the synthetic index of test_cardinal_cards.

All media here is generated: noise JPEGs, an ffmpeg test-pattern clip and a click
track at a known tempo. Films render at 320x180 to keep the tests fast.
"""

import copy
import json
import shutil
import subprocess
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_cardinal_cards import DIM, AxisEmbedder, embedding, index_home, library_2026  # noqa: F401

from cardinal import (
    beats,
    captions,
    cli,
    config,
    documentary,
    looks,
    query,
    store,
    storyboard,
    themes,
    timeline,
)

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

CLICK_BPM = 120


def click_track(path: Path, seconds: float = 40.0, bpm: float = CLICK_BPM) -> Path:
    """A 440 Hz tone with a sharp click on every beat, as a 16-bit mono WAV."""
    rate = 22050
    t = np.arange(int(seconds * rate)) / rate
    signal = 0.05 * np.sin(2 * np.pi * 440 * t)
    for start in np.arange(0, seconds, 60.0 / bpm):
        i = int(start * rate)
        n = min(400, len(signal) - i)
        signal[i:i + n] += np.hanning(800)[400:400 + n] * np.sign(np.sin(np.arange(n) * 0.9))
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(signal, -1, 1) * 32000).astype(np.int16).tobytes())
    return path


def test_clip(path: Path) -> Path:
    """A 4-second test pattern with creation time and location tags, to prove they are dropped."""
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc=duration=4:size=320x240:rate=24", "-metadata",
                    "creation_time=2026-08-02T12:00:00Z", "-metadata",
                    "location=+48.8566+002.3522/", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


test_clip.__test__ = False  # a helper, not a test


@pytest.fixture
def small_film(monkeypatch):
    """Film settings small enough for CI: 320x180, a 45 s documentary, a 12 s trailer."""
    settings = copy.deepcopy(config.load())
    settings["film"].update(width=320, height=180, documentary_seconds=45, trailer_seconds=12)
    monkeypatch.setattr(config, "load", lambda: settings)
    monkeypatch.setattr(themes, "load_embedder", AxisEmbedder)
    return settings


@pytest.fixture
def film_home(index_home, tmp_path, small_film):  # noqa: F811
    """The synthetic 2026 index plus one real video clip in August."""
    from test_cardinal_cards import row

    lib = tmp_path / "library"
    rows = library_2026(lib)
    clip = test_clip(lib / "beach_clip.mp4")
    video = row(lib, "beach_clip.mp4", datetime(2026, 8, 2, 16), "the ocean", seed=900,
                media="video", duration=4.0, quality=0.9)
    rows.append({**video, "path": str(clip), "width": 320, "height": 240})
    store.write_year(2026, rows, DIM, lib)
    return index_home


def probe(path: Path) -> dict:
    result = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
                             "-show_streams", str(path)], capture_output=True, text=True,
                            check=True)
    return json.loads(result.stdout)


# Looks


def test_identity_look_changes_nothing(tmp_path):
    table = looks.lut_table(looks.Look("identity"), size=5)
    steps = np.linspace(0, 1, 5)
    assert np.allclose(table[:5, 0], steps) and np.allclose(table[::5, 1][:5], steps)
    cube = looks.write_cube(looks.LOOKS["retro"], tmp_path / "retro.cube").read_text()
    assert "LUT_3D_SIZE 33" in cube and len(cube.splitlines()) == 33 ** 3 + 2
    image = Image.new("RGB", (8, 8), (40, 120, 200))
    same = image.filter(looks.pillow_filter(looks.Look("identity")))
    assert np.abs(np.asarray(same, int) - np.asarray(image, int)).max() <= 1


def test_looks_differ():
    gray = np.array([[0.1, 0.1, 0.1], [0.5, 0.4, 0.3]])
    retro = looks.apply_look(gray, looks.LOOKS["retro"])
    assert retro[0, 0] > 0.1  # lifted blacks
    montage = looks.apply_look(gray, looks.LOOKS["montage"])
    assert montage[1, 0] - montage[1, 2] > 0.2  # more saturated than the input


# Beats


def test_fixed_grid():
    grid = beats.fixed_grid(100, 10)
    assert grid.interval == pytest.approx(0.6) and grid.times[0] == 0.0
    assert grid.times[-1] >= 10 and grid.beats_for(3.6) == 6


def test_beats_from_click_track(tmp_path):
    grid = beats.beat_grid(click_track(tmp_path / "clicks.wav", 20), 60, 100)
    assert grid.source == "music"
    assert grid.interval == pytest.approx(60 / CLICK_BPM, abs=0.03)
    assert grid.music_seconds == pytest.approx(20, abs=0.1)
    assert grid.times[-1] >= 60  # continues past the end of the music


# Storyboard


def story_row(n: int, when: datetime, theme: str, quality: float = 0.5, media="photo") -> dict:
    return {"path": f"/lib/{n:03d}.jpg", "captured_at": when, "time_source": "exif",
            "media_type": media, "theme": theme, "quality": quality, "width": 4000,
            "height": 3000, "duration_s": 5.0 if media == "video" else None,
            "excluded": False, "duplicate_of": None, "moment_id": n,
            "embedding": embedding(theme, n)}


def year_rows() -> list[dict]:
    names = ["the ocean", "running races", "snow", "food"]
    return [story_row(n, datetime(2026, 1 + n % 12, 1 + n % 27, 12), names[n % 4],
                      quality=0.3 + (n % 7) / 10) for n in range(60)]


WEIGHTS = config.load()["film"]["score"]


def test_acts_cut_at_seasons():
    acts = storyboard.split_acts(storyboard.candidates(year_rows(), 1.0))
    assert len(acts) == 3
    for act in acts[1:]:
        assert act.candidates[0]["captured_at"].month in storyboard.SEASON_STARTS
    assert acts[0].span == "January to May"


def test_acts_without_season_cut():
    summer = [story_row(n, datetime(2026, 7, 1 + n % 28, 12), "the ocean") for n in range(12)]
    acts = storyboard.split_acts(storyboard.candidates(summer, 1.0))
    assert [len(a.candidates) for a in acts] == [4, 4, 4]
    few = storyboard.split_acts(storyboard.candidates(summer[:5], 1.0))
    assert len(few) == 1


def test_allocate():
    assert storyboard.allocate(10, [10, 20, 30]) == [2, 3, 5]
    assert storyboard.allocate(100, [1, 2, 3]) == [1, 2, 3]


def test_takes_are_deterministic_and_different():
    rows = year_rows()

    def picked(take):
        board = storyboard.build(rows, 15, WEIGHTS, take, 1920, 1.0)
        return [s["path"] for s in board.shots()]

    assert picked(1) == picked(1)
    assert picked(2) == picked(2)
    assert picked(2) != picked(1) and picked(3) != picked(2)


def test_theme_diversity_weight():
    # Eight candidates make one act, so all four picks come from the same pool.
    rows = [story_row(n, datetime(2026, 7, 1, 8 + n), "the ocean", 0.9) for n in range(6)]
    rows += [story_row(n, datetime(2026, 7, 2 + n, 9), "food", 0.5) for n in range(6, 8)]
    no_diversity = {**WEIGHTS, "theme_diversity": 0.0, "same_day": 0.0}
    board = storyboard.build(rows, 4, no_diversity, 1, 1920, 1.0)
    assert {s["theme"] for s in board.shots()} == {"the ocean"}
    board = storyboard.build(rows, 4, WEIGHTS, 1, 1920, 1.0)
    assert {s["theme"] for s in board.shots()} == {"the ocean", "food"}
    explain = board.explain
    assert len(explain) == 8 and sum(e["picked"] for e in explain) == 4
    assert set(explain[0]["components"]) == {"quality", "resolution", "video"}


def test_cuts_fall_on_beats():
    board = storyboard.build(year_rows(), 12, WEIGHTS, 1, 1920, 1.0)
    for act in board.acts:
        act.title = "x"
    grid = beats.fixed_grid(120, 60)
    segments = timeline.documentary(board, grid, "2026: A Documentary", ["a?", "b?", "c?"],
                                    2.0, 12, 3.0, 1)
    starts = set(np.round(grid.times, 6))
    assert all(round(s.start, 6) in starts and round(s.end, 6) in starts for s in segments)
    assert [s.kind for s in segments][:2] == ["title", "chapter"] and segments[-1].kind == "end"


# Captions


def test_zero_shot_captions_are_literal():
    labels = themes.load_labels()
    captioner = captions.ZeroShotCaptioner(AxisEmbedder(), labels)
    shot = story_row(1, datetime(2026, 4, 12, 8), "running races")
    assert captioner.caption(shot) == "Running races in the morning."
    shots = [shot, story_row(2, datetime(2026, 4, 12, 9), "running races"),
             story_row(3, datetime(2026, 4, 13, 19), "the ocean")]
    caps = [captioner.caption(s) for s in shots]
    assert captioner.chapter_title(shots, caps) == "Running races and the ocean"


def test_track_b_text_is_made_neutral():
    assert captions.neutral_people("A man and two women run a race.") == (
        "A person and two people run a race.")
    assert captions.one_line("A dog on a beach. It is sunny.\nMore") == "A dog on a beach."


# Query


def test_query_search_uses_vector_index(film_home):
    from cardinal import moments, paths

    uri = paths.year_table(2026)
    moments.write_moments(uri)
    q = AxisEmbedder().embed_texts([query.query_prompt("running races")])[0]
    found = query.search(uri, q, top_k=50, margin=0.2, index_min_rows=10_000)
    assert found and all("race" in p for p in found)
    assert query.ensure_vector_index(uri, min_rows=1)  # builds the IVF index
    indexed = query.search(uri, q, top_k=50, margin=0.2, index_min_rows=1)
    assert set(indexed) == set(found)


# End to end


def test_documentary_command(film_home, tmp_path, capsys):
    music = click_track(tmp_path / "clicks.wav")
    assert cli.main(["documentary", "--music", str(music), "--explain", "--letterbox",
                     "--places"]) == 0
    out = capsys.readouterr().out
    film = film_home / "out" / "film" / "2026-documentary.mp4"
    info = probe(film)
    assert float(info["format"]["duration"]) == pytest.approx(45, abs=3)
    kinds = sorted(s["codec_type"] for s in info["streams"])
    assert kinds == ["audio", "video"]
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (320, 180)
    explain = json.loads((film_home / "out" / "film" / "2026-documentary.explain.json")
                         .read_text())
    assert any(e["picked"] for e in explain) and any(e["media_type"] == "video" for e in explain)
    # The summary and the run log hold counts and timings, never paths, captions or places.
    log = (film_home / "runs" / "film.jsonl").read_text()
    for text in (out, log):
        assert "ocean_" not in text and "Paris" not in text and "morning" not in text
    stats = json.loads(log.splitlines()[-1])
    assert stats["captioner"] == "siglip-zero-shot" and stats["beat_source"] == "music"


def test_film_carries_no_metadata(film_home, tmp_path):
    music = click_track(tmp_path / "clicks.wav")
    documentary.run_film("trailer", music=music, places_enabled=True)
    film = film_home / "out" / "film" / "2026-trailer.mp4"
    info = probe(film)
    tags = dict(info["format"].get("tags", {}))
    for stream in info["streams"]:
        tags.update(stream.get("tags", {}))
    allowed = {"major_brand", "minor_version", "compatible_brands", "language", "handler_name",
               "vendor_id"}
    assert set(tags) <= allowed, tags
    raw = film.read_bytes()
    for marker in (b"Exif", b"location", b"\xa9xyz", b"creation_time", b"SyntheticCam",
                   b"Lavf", b"+48.8566"):
        assert marker not in raw
    assert float(info["format"]["duration"]) <= 13


def test_takes_and_styles_render(film_home):
    first = documentary.run_film("documentary", style="montage", take=2)
    again = documentary.run_film("documentary", style="montage", take=2)
    assert first["chapters"] == again["chapters"] and first["shots"] == again["shots"]
    assert Path(first["file"]).name == "2026-documentary-take2.mp4"
    retro = documentary.run_film("trailer", style="retro", take=3)
    assert retro["beat_source"] == "fixed" and Path(retro["file"]).exists()


def test_query_film(film_home):
    result = documentary.run_film("documentary", query_text="running races", explain=True)
    assert Path(result["file"]).name == "2026-documentary-running-races.mp4"
    explain = json.loads(Path(result["explain_files"][0]).read_text())
    assert explain and all(e["theme"] == "running races" for e in explain)
    assert all("query" in e["components"] for e in explain)


def test_edited_chapter_titles_are_used(film_home):
    documentary.save_title_edits("2026", {1: "Spring things"})
    result = documentary.run_film("documentary")
    assert result["chapters"][0]["title"] == "Spring things"


def test_track_b_captions_when_its_checkpoint_is_local(film_home, tmp_path):
    from test_cardinal_read import tiny_model_dir

    folder = tiny_model_dir(tmp_path)
    (film_home / "models").mkdir(parents=True, exist_ok=True)
    folder.rename(film_home / "models" / "track-b")
    result = documentary.run_film("documentary")
    assert result["captioner"] == "track-b"
    assert all(chapter["title"] for chapter in result["chapters"])


def test_cursor_runs_past_the_end_of_a_short_grid():
    """A film shorter than its fixed cards used to raise IndexError."""
    from cardinal import beats, timeline

    grid = beats.fixed_grid(bpm=120, seconds=2.0)  # 0.5 s beats, a few beats long
    cursor = timeline.Cursor(grid)
    start, end = cursor.take(20.0)  # far past the last beat
    assert start == 0.0
    assert abs(end - 20.0) < 1e-6
    start2, end2 = cursor.take(1.0)
    assert start2 == end and abs(end2 - 21.0) < 1e-6
