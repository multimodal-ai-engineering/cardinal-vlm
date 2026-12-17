"""Themes, places, card plugins and rendering on a synthetic index.

The index is written directly with store.write_year so every expected number below
can be checked by hand. Embeddings are one-hot style vectors: label i of labels.txt
points along axis i, and a photo "of the ocean" points along the ocean axis plus noise.
"""

from datetime import datetime
from pathlib import Path

import lance
import numpy as np
import pytest
from PIL import Image

from cardinal import card_index, cli, make_cards, moments, places, render, store, themes
from cardinal.cards import discover

DIM = 64
LABELS = themes.load_labels()
AXIS = {label.name: i for i, label in enumerate(LABELS)}
PARIS = (48.857, 2.352)  # a public city centre, not anyone's photo location
OPEN_OCEAN = (0.0, -140.0)  # far from any city

BUILTIN = ["year_in_numbers", "busiest", "top_themes", "top_places", "firsts",
           "best_per_month", "reflection", "race_days", "outdoor_vs_screen"]


class AxisEmbedder:
    """Text side of a fake SigLIP: the prompt for label i is the unit vector e_i."""

    dim = DIM

    def embed_texts(self, texts):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            name = text.removeprefix("a photo of ").removesuffix(".")
            out[row, AXIS[name]] = 1.0
        return out


def embedding(theme: str, seed: int, noise: float = 0.05) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.normal(scale=noise, size=DIM)
    v[AXIS[theme]] += 1.0
    return (v / np.linalg.norm(v)).astype(np.float32).tolist()


def write_photo(path: Path, seed: int, gps: tuple | None) -> None:
    """A small noise JPEG with camera and GPS EXIF, to prove exports drop it."""
    rng = np.random.default_rng(seed)
    exif = Image.Exif()
    exif[271] = "SyntheticCam"
    if gps:
        g = exif.get_ifd(0x8825)
        g[1], g[2] = "N" if gps[0] >= 0 else "S", (abs(gps[0]), 0.0, 0.0)
        g[3], g[4] = "E" if gps[1] >= 0 else "W", (abs(gps[1]), 0.0, 0.0)
    image = Image.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8))
    image.save(path, exif=exif)


def random_phash(seed: int) -> str:
    # Random 64-bit hashes differ in about 32 bits, far from the near-duplicate rule.
    return f"{int(np.random.default_rng(seed).integers(0, 2**63)):016x}"


def row(folder: Path, name: str, when: datetime, theme: str, seed: int, *, media="photo",
        quality=0.5, gps=None, time_source="exif", excluded=False, reason=None,
        duration=None, noise=0.05) -> dict:
    path = folder / name
    if media != "video":
        write_photo(path, seed, gps)
    return {
        "path": str(path), "year": when.year, "media_type": media, "file_format": "jpg",
        "captured_at": when, "time_source": time_source,
        "gps_lat": gps[0] if gps else None, "gps_lon": gps[1] if gps else None,
        "width": 128, "height": 96, "duration_s": duration, "sha256": f"{seed:064x}",
        "phash": random_phash(seed), "is_preview": False, "camera_make": "SyntheticCam",
        "camera_model": None, "screen_like": False, "sharpness": 100.0, "exposure": 0.5,
        "quality": quality, "label": "photo", "label_prob": 0.9, "excluded": excluded,
        "exclude_reason": reason, "user_included": False, "embedding": embedding(theme, seed, noise),
    }


def library_2026(folder: Path) -> list[dict]:
    rows, seed = [], 0

    def add(*args, **kwargs):
        nonlocal seed
        seed += 1
        rows.append(row(folder, *args, seed=seed, **kwargs))

    for i in range(10):  # one beach day: 10 clock hours, one day
        add(f"ocean_{i}.jpg", datetime(2026, 7, 4, 10 + i), "the ocean",
            quality=0.5 + i / 20, gps=PARIS)
    add("clip.mov", datetime(2026, 7, 5, 12), "the ocean", media="video", duration=1800.0)
    add("VIDEO-other_preview.jpeg", datetime(2026, 7, 6, 12), "the ocean", media="video_preview")
    for i in range(6):  # a race day
        # Two minutes apart: separate moments, all within one clock hour.
        add(f"race_{i}.jpg", datetime(2026, 4, 12, 8, 2 * i), "running races", gps=OPEN_OCEAN)
    for i in range(2):  # too few photos to count as a race day
        add(f"race_late_{i}.jpg", datetime(2026, 4, 20, 9, 2 * i), "running races")
    for day in (1, 2, 3):
        add(f"home_{day}.jpg", datetime(2026, 3, day, 18), "home interiors")
    add("home_mtime.jpg", datetime(2026, 11, 20, 9), "home interiors", time_source="mtime")
    for when in (datetime(2026, 3, 10, 21), datetime(2026, 3, 10, 21, 30),
                 datetime(2026, 3, 10, 22)):
        add(f"shot_{when:%H%M}.jpg", when, "desks and workspaces", excluded=True,
            reason="screenshot")
    return rows


def library_2025(folder: Path) -> list[dict]:
    return [row(folder, f"old_{i}.jpg", datetime(2025, 5, 1 + i, 12), "home interiors",
                seed=100 + i) for i in range(5)]


@pytest.fixture
def index_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("CARDINAL_HOME", str(home))
    lib = tmp_path / "library"
    lib.mkdir()
    store.write_year(2026, library_2026(lib), DIM, lib)
    store.write_year(2025, library_2025(lib), DIM, lib)
    for uri in store.year_tables():
        moments.write_moments(uri)
    themes.run_themes(store.year_tables(), AxisEmbedder())
    return home


def load(places_enabled=False, year=None):
    return card_index.load(year, places_enabled)


def run(card_id, index):
    card = next(c for c in discover() if c.id == card_id)
    return card.run(index)


# Themes


def test_choose_k():
    assert [themes.choose_k(n) for n in (0, 1, 2, 24, 100, 1000, 10_000)] == [
        0, 1, 2, 3, 7, 22, 30]


def test_themes_stored_in_index(index_home):
    dataset = lance.dataset(str(index_home / "index" / "2026.lance"))
    rows = dataset.to_table(columns=["path", "excluded", "theme_id", "theme"]).to_pylist()
    kept = [r for r in rows if not r["excluded"]]
    assert len({r["theme_id"] for r in kept}) == 3
    assert {r["theme"] for r in kept} == {"the ocean", "running races", "home interiors"}
    # Excluded screenshots never become a theme.
    assert all(r["theme_id"] is None for r in rows if r["excluded"])
    assert any(tag.startswith("themes-k3-") for tag in dataset.tags.list())


def test_reindex_after_themes(index_home, tmp_path):
    # Indexing again must work once the table has theme columns.
    lib = tmp_path / "library"
    store.write_year(2026, library_2026(lib)[:3], DIM, lib)
    assert lance.dataset(str(index_home / "index" / "2026.lance")).count_rows() == 3


def test_labels_are_scenes_not_people():
    names = {label.name for label in LABELS}
    assert {"the ocean", "running races"} <= names
    for word in ("person", "man", "woman", "face", "friend", "selfie", "family"):
        assert not any(word in name.split() for name in names)
    assert {label.kind for label in LABELS} <= {"outdoor", "indoor", "either"}


# Places


def test_nearest_city_offline():
    assert places.nearest_cities([PARIS, OPEN_OCEAN]) == ["Paris, France", None]


def test_bundled_city_file_is_small():
    path = Path(places.__file__).parent / "data" / "cities15000.tsv.gz"
    assert path.stat().st_size < 3_000_000


def test_index_hides_coordinates(index_home):
    row_ = load(places_enabled=True).items()[0]
    assert "gps_lat" not in row_ and "embedding" not in row_
    with pytest.raises(TypeError):
        row_["theme"] = "changed"  # read-only


# Cards


def test_plugin_discovery_builtin():
    assert [c.id for c in discover()] == BUILTIN


def test_plugin_discovery_custom_folder(tmp_path):
    (tmp_path / "zebra.py").write_text("def card(index):\n    return {'title': 'z'}\n")
    (tmp_path / "early.py").write_text("ORDER = 1\ndef card(index):\n    return None\n")
    (tmp_path / "_helper.py").write_text("def card(index):\n    return {}\n")
    (tmp_path / "not_a_card.py").write_text("X = 1\n")
    assert [c.id for c in discover([tmp_path])] == ["early", "zebra"]


def test_year_in_numbers(index_home):
    data = run("year_in_numbers", load())
    assert data["headline"] == "24"
    assert data["lines"] == ["22 photos", "24 moments", "2 videos", "0.5 hours of video",
                             "8 days with at least one photo or video"]
    assert "(0 exact copies, 0 near copies)" in data["note"]
    assert data["note"].endswith("no known length: 1.")


def test_busiest(index_home):
    data = run("busiest", load())
    assert data["headline"] == "July"
    assert data["lines"] == ["12 moments in July",
                             "Busiest day: Saturday, July 4, with 10 moments"]
    assert "within 60 seconds" in data["note"] and data["note"].endswith("(1 of 24).")


def test_top_themes(index_home):
    data = run("top_themes", load())
    assert data["headline"] == "You photographed the ocean 12 times"
    assert data["lines"] == ["running races: 8", "home interiors: 4"]
    assert data["images"][0]["path"].endswith("ocean_9.jpg")  # best quality


def test_top_places_off_by_default(index_home):
    assert "skip" in run("top_places", load())
    data = run("top_places", load(places_enabled=True))
    assert data["headline"] == "1 city"
    assert data["lines"] == ["Paris, France: 10"]
    assert "GeoNames" in data["note"]


def test_firsts(index_home):
    data = run("firsts", load())
    assert data["headline"] == "+380% photos and videos vs 2025"
    assert data["lines"] == ["First year you photographed the ocean: 12 times",
                             "First year you photographed running races: 8 times"]
    assert "skip" in run("firsts", load(year=2025))  # no 2024 index
    with_places = run("firsts", load(places_enabled=True))["lines"]
    assert with_places[-1] == "Cities not in your 2025 photos: 1"


def test_best_per_month(index_home):
    images = run("best_per_month", load())["images"]
    assert [i["caption"] for i in images] == ["Mar", "Apr", "Jul"]
    assert images[2]["path"].endswith("ocean_9.jpg")


def test_reflection_asks_only(index_home):
    lines = run("reflection", load())["lines"]
    assert len(lines) == 4 and all(line.endswith("?") for line in lines)
    assert "July" in lines[0] and lines[1].startswith("January had 0 photos")
    assert "March 1" in lines[2] and "the ocean 12 times" in lines[3]


def test_race_days(index_home):
    data = run("race_days", load())
    assert data["headline"] == "1 race day"
    assert data["lines"] == ["April 12: 6 photos"]


def test_outdoor_vs_screen(index_home):
    data = run("outdoor_vs_screen", load())
    # Outdoor: 10 ocean hours + video + still frame + 2 race hours. Screen: 21:00, 22:00.
    assert data["lines"] == ["14 hours with an outdoor photo", "2 hours with a screenshot"]
    assert "does not measure time" in data["note"]


# Rendering


def test_render_strips_exif_and_gps(index_home, tmp_path):
    data = run("top_themes", load())
    source = Image.open(data["images"][0]["path"])
    assert source.getexif().get_ifd(0x8825)  # the source has GPS
    out = render.render(data, tmp_path / "card.png")
    image = Image.open(out)
    assert image.size == (1080, 1920)
    assert len(image.getexif()) == 0
    assert "exif" not in image.info and not image.info.get("icc_profile")
    raw = out.read_bytes()
    assert b"eXIf" not in raw and b"Exif" not in raw and b"tEXt" not in raw


def test_cards_command(index_home, monkeypatch, capsys):
    monkeypatch.setattr(themes, "load_embedder", AxisEmbedder)
    assert cli.main(["cards"]) == 0
    out = capsys.readouterr().out
    files = sorted(p.name for p in (index_home / "out" / "cards").glob("*.png"))
    assert files == ["01_year_in_numbers.png", "02_busiest.png", "03_top_themes.png",
                     "05_firsts.png", "06_best_per_month.png", "07_reflection.png",
                     "08_race_days.png", "09_outdoor_vs_screen.png"]
    assert "top_places" in out and "skipped" in out
    # The summary holds ids and timings, never paths or place names.
    assert "ocean_" not in out and "Paris" not in out
    log = (index_home / "runs" / "cards.jsonl").read_text()
    assert "ocean_" not in log and "Paris" not in log


def test_cards_command_places(index_home, monkeypatch):
    monkeypatch.setattr(themes, "load_embedder", AxisEmbedder)
    stats = make_cards.run_cards(places_enabled=True, only={"top_places"})
    assert [r["status"] for r in stats["cards"]] == ["rendered"]


# Duplicates and moments


def test_dedup_threshold_matches_pipeline():
    import yaml

    pipeline = yaml.safe_load(Path("configs/pipeline.yaml").read_text())
    assert (moments.load_config()["dedup"]["phash_max_distance"]
            == pipeline["dedup"]["phash_max_distance"])


def burst(folder: Path, n: int = 9) -> list[dict]:
    """n shots in the same second, near-identical embeddings, distinct pHashes."""
    when = datetime(2026, 5, 1, 12, 0, 0)
    return [row(folder, f"burst_{i}.jpg", when, "dogs", seed=500 + i, quality=0.3 + i / 100,
                noise=0.01) for i in range(n)]


def test_burst_of_nine_is_one_moment(tmp_path):
    rows = burst(tmp_path)
    values = moments.annotate_rows(rows)
    assert len({v["moment_id"] for v in values.values()}) == 1
    reps = [p for p, v in values.items() if v["moment_representative"]]
    assert reps == [rows[-1]["path"]]  # best quality
    assert all(v["duplicate_of"] is None for v in values.values())


def test_moment_needs_time_and_look(tmp_path):
    rows = burst(tmp_path, 3)
    later = row(tmp_path, "later.jpg", datetime(2026, 5, 1, 12, 5), "dogs", seed=600)
    other = row(tmp_path, "other.jpg", datetime(2026, 5, 1, 12, 0, 1), "the ocean", seed=601)
    values = moments.annotate_rows(rows + [later, other])
    ids = {p.rsplit("/", 1)[1]: v["moment_id"] for p, v in values.items()}
    assert ids["burst_0.jpg"] == ids["burst_2.jpg"]
    assert len({ids["burst_0.jpg"], ids["later.jpg"], ids["other.jpg"]}) == 3


def test_duplicates_exact_and_near(tmp_path):
    a = row(tmp_path, "a.jpg", datetime(2026, 6, 1, 9), "dogs", seed=700, quality=0.9)
    copy = {**a, "path": str(tmp_path / "copy.jpg"), "quality": 0.5}
    flipped = int(a["phash"], 16) ^ 0b1011  # 3 bits differ: within 4
    near = {**a, "path": str(tmp_path / "near.jpg"), "sha256": "f" * 64,
            "phash": f"{flipped:016x}", "quality": 0.4}
    far = {**near, "path": str(tmp_path / "far.jpg"), "sha256": "e" * 64,
           "phash": f"{int(a['phash'], 16) ^ 0b11111:016x}"}  # 5 bits: kept
    shot = {**copy, "path": str(tmp_path / "shot.png"), "excluded": True}
    values = moments.annotate_rows([a, copy, near, far, shot])
    by_name = {p.rsplit("/", 1)[1]: v for p, v in values.items()}
    assert by_name["copy.jpg"]["duplicate_type"] == "exact_sha256"
    assert by_name["near.jpg"]["duplicate_type"] == "near_phash"
    assert by_name["copy.jpg"]["duplicate_of"] == a["path"]  # best quality kept
    assert by_name["far.jpg"]["duplicate_of"] is None
    assert by_name["shot.png"]["duplicate_of"] is None  # excluded items left alone
    assert by_name["copy.jpg"]["moment_id"] is None


def test_cards_count_burst_once(index_home, tmp_path):
    lib = tmp_path / "library"
    rows = library_2026(lib)
    ocean = rows[0]
    rows += burst(lib)
    rows.append({**ocean, "path": str(lib / "ocean_copy.jpg")})  # exact copy
    store.write_year(2026, rows, DIM, lib)
    stats = moments.write_moments(index_home / "index" / "2026.lance")
    assert (stats["exact_sha256"], stats["near_phash"], stats["moments"]) == (1, 0, 25)
    themes.run_themes(store.year_tables(), AxisEmbedder())
    index = load()
    assert len(index.photos()) == 31  # 22 + 9 burst shots; the copy is not counted
    numbers = run("year_in_numbers", index)
    assert numbers["lines"][:2] == ["31 photos", "25 moments"]
    assert "(1 exact copies, 0 near copies)" in numbers["note"]
    assert run("top_themes", index)["lines"][-1] == "dogs: 1"
    assert run("busiest", index)["headline"] == "July"
