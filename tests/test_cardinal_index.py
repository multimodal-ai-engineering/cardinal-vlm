"""`cardinal index`, `excluded`, `include` and `forget` on a synthetic library."""

import os

import lance
import numpy as np
import pytest
from PIL import Image
from test_cardinal_synthetic import FakeEmbedder, make_library

from cardinal import cli, filters, indexer, quality


@pytest.fixture
def indexed(tmp_path, monkeypatch, capsys):
    library = tmp_path / "library"
    expected = make_library(library)
    home = tmp_path / "home"
    monkeypatch.setenv("CARDINAL_HOME", str(home))
    monkeypatch.setattr(indexer, "load_default_embedder", FakeEmbedder)
    assert cli.main(["index", str(library)]) == 0
    output = capsys.readouterr().out
    rows = lance.dataset(str(home / "index" / "2026.lance")).to_table().to_pylist()
    return {"library": library, "home": home, "rows": rows, "out": output, **expected}


def by_name(rows, name):
    return next(r for r in rows if r["path"].endswith("/" + name))


def test_walk_skips_dotfiles_and_non_media(indexed):
    names = {r["path"].rsplit("/", 1)[1] for r in indexed["rows"]}
    assert len(indexed["rows"]) == indexed["photos"] + indexed["videos"]
    assert "skip.jpg" not in names and ".dotfile.jpg" not in names
    assert "notes.txt" not in names


def test_metadata(indexed):
    rows = indexed["rows"]
    full = by_name(rows, "full.jpg")
    assert full["time_source"] == "exif"
    assert full["captured_at"].isoformat() == "2026-03-14T09:26:53"
    assert full["gps_lat"] == pytest.approx(10.5)
    assert full["gps_lon"] == pytest.approx(-20.25)
    assert (full["width"], full["height"]) == (2400, 1800)
    assert len(full["sha256"]) == 64 and len(full["phash"]) == 16
    assert len(full["embedding"]) == FakeEmbedder.dim
    assert by_name(rows, "no_exif.jpg")["time_source"] == "mtime"


def test_preview_detection(indexed):
    rows = indexed["rows"]
    assert by_name(rows, "img_preview.jpeg")["is_preview"]  # by name
    assert by_name(rows, "thumb.jpg")["is_preview"]  # by size
    assert "preview-only:      2" in indexed["out"]
    assert not by_name(rows, "full.jpg")["is_preview"]


def test_video(indexed):
    if not indexed["videos"]:
        pytest.skip("ffmpeg not installed")
    clip = by_name(indexed["rows"], "clip.mp4")
    assert clip["media_type"] == "video"
    assert clip["duration_s"] == pytest.approx(3.0, abs=0.2)
    assert clip["time_source"] == "video_tag"
    assert (clip["width"], clip["height"]) == (320, 240)


def test_screenshots_excluded_and_summary(indexed):
    excluded = {r["path"].rsplit("/", 1)[1] for r in indexed["rows"] if r["excluded"]}
    assert excluded == {"shot.jpg", "screen.png"}
    out = indexed["out"]
    assert f"Indexed {indexed['photos'] + indexed['videos']} items" in out
    assert "screenshot 2" in out
    # The summary is aggregate only: no file names, no coordinates.
    assert "full.jpg" not in out and "10.5" not in out


def test_excluded_include_and_reindex(indexed, capsys):
    assert cli.main(["excluded"]) == 0
    listed = capsys.readouterr().out
    assert "shot.jpg" in listed and "2 excluded" in listed

    shot = by_name(indexed["rows"], "shot.jpg")["path"]
    assert cli.main(["include", shot]) == 0
    assert cli.main(["include", str(indexed["library"] / "missing.jpg")]) == 1
    capsys.readouterr()

    # Re-indexing keeps the user's choice and writes a new tagged version.
    assert cli.main(["index", str(indexed["library"])]) == 0
    dataset = lance.dataset(str(indexed["home"] / "index" / "2026.lance"))
    row = by_name(dataset.to_table().to_pylist(), "shot.jpg")
    assert row["user_included"] and not row["excluded"]
    # Each index run tags the rows it wrote and the moments it derived from them.
    tags = sorted(dataset.tags.list())
    assert len(tags) == 4
    assert sum(t.startswith("index-") for t in tags) == sum(t.startswith("moments-") for t in tags)
    assert dataset.count_rows() == indexed["photos"] + indexed["videos"]


def test_forget(indexed, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert cli.main(["forget"]) == 1
    assert indexed["home"].exists()
    assert cli.main(["forget", "--yes"]) == 0
    assert not indexed["home"].exists()


def test_filters_and_quality_units():
    import numpy as np
    from PIL import Image, ImageFilter

    assert filters.screen_like_metadata(False, 1179, 2556)
    assert not filters.screen_like_metadata(True, 1179, 2556)
    probs = {"photo": 0.1, "screenshot": 0.1, "receipt": 0.7, "document": 0.05, "id_card": 0.05}
    assert filters.exclusion_reason(False, "jpeg", True, False, probs) == "receipt"
    shot = {**probs, "screenshot": 0.8, "receipt": 0.0}
    assert filters.exclusion_reason(False, "jpeg", False, False, shot) == "screenshot"
    assert filters.exclusion_reason(False, "jpeg", True, False, shot) is None
    sharp = Image.fromarray(np.random.default_rng(0).integers(0, 255, (256, 256, 3), np.uint8))
    blurry = sharp.filter(ImageFilter.GaussianBlur(6))
    assert quality.quality(sharp)["sharpness"] > quality.quality(blurry)["sharpness"]
    assert quality.exposure_score(np.zeros((8, 8))) == 0.0


def test_version_is_light():
    import subprocess
    import sys

    code = (
        "import sys, cardinal.cli; assert 'torch' not in sys.modules and 'numpy' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    with pytest.raises(SystemExit):
        cli.main(["--version"])


def test_video_preview_is_not_a_screenshot(tmp_path, monkeypatch, capsys):
    """A still frame exported from a video: 16:9, no camera EXIF, `VIDEO-..._preview.jpeg`."""
    import os

    from test_cardinal_synthetic import _noise_image

    from cardinal import media

    library = tmp_path / "library"
    library.mkdir()
    _noise_image(1920, 1080, 11).save(library / "VIDEO-2026-03-16-synthetic_preview.jpeg")
    # The same frame under a photo name, saved as PNG: the metadata rule calls it a screenshot.
    _noise_image(1920, 1080, 11).save(library / "frame.png")
    for path in library.iterdir():
        os.utime(path, (1_780_000_000, 1_780_000_000))  # no EXIF time: a fixed 2026 mtime
    monkeypatch.setenv("CARDINAL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(indexer, "load_default_embedder", FakeEmbedder)
    assert cli.main(["index", str(library)]) == 0
    out = capsys.readouterr().out
    rows = lance.dataset(str(tmp_path / "home" / "index" / "2026.lance")).to_table().to_pylist()

    preview = by_name(rows, "VIDEO-2026-03-16-synthetic_preview.jpeg")
    assert preview["media_type"] == "video_preview"
    assert preview["screen_like"] and not preview["excluded"]
    assert preview["is_preview"]
    assert by_name(rows, "frame.png")["exclude_reason"] == "screenshot"
    assert "1 video previews" in out

    # Library metadata can mark a frame as video too, whatever its name.
    assert media.media_type_of(library / "frame.jpeg", metadata_says_video=True) == "video_preview"
    assert media.media_type_of(library / "VIDEO-x_preview.png") == "photo"



def test_video_exclusion_rules():
    """Videos: screen recordings by metadata only; content labels at a stricter threshold."""
    uniform = {"photo": 0.2, "screenshot": 0.2, "receipt": 0.2, "document": 0.2, "id_card": 0.2}
    shot = {**uniform, "screenshot": 0.99, "photo": 0.0}
    receipt = {**uniform, "receipt": 0.7, "photo": 0.0}
    sure_receipt = {**uniform, "receipt": 0.95, "photo": 0.0}
    reason = filters.exclusion_reason
    for kind in ("video_preview", "video"):
        # A strong zero-shot "screenshot" score alone never excludes a video.
        assert reason(False, "jpeg", False, True, shot, kind) is None
        assert reason(True, "jpeg", False, True, uniform, kind) is None
        assert reason(False, "jpeg", False, False, receipt, kind) is None  # 0.7 < 0.9
        assert reason(False, "jpeg", False, False, sure_receipt, kind) == "receipt"
        assert reason(False, "mov", False, False, uniform, kind,
                      name="ScreenRecording_03-16-2026.MP4") == "screen_recording"
        assert reason(False, "mov", False, False, uniform, kind,
                      name="Screen Recording 2026-03-16.mov") == "screen_recording"
        assert reason(False, "mov", False, False, uniform, kind,
                      library_says_screen_recording=True) == "screen_recording"
    # Photos keep the old rule.
    assert reason(False, "jpeg", False, True, shot, "photo") == "screenshot"
    assert reason(False, "jpeg", False, False, receipt, "photo") == "receipt"


class ScreenshotEmbedder(FakeEmbedder):
    """A fake SigLIP that is sure every image is "a screenshot of a phone"."""

    logit_scale = 100.0

    def embed_images(self, images):
        out = np.zeros((len(images), self.dim), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    def embed_texts(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i, 0 if "screenshot" in text else i + 1] = 1.0
        return out


def test_dark_video_still_is_not_excluded(tmp_path, monkeypatch):
    """A dark, low-contrast party frame that zero-shot scores as a screenshot is kept."""

    library = tmp_path / "library"
    library.mkdir()
    rng = np.random.default_rng(3)
    dark = rng.integers(8, 20, (1080, 1920, 3), dtype=np.uint8)
    Image.fromarray(dark).save(library / "VIDEO-2026-12-31-party_preview.jpeg")
    # Control: a camera-less photo with the same score is still excluded.
    Image.fromarray(dark).save(library / "plain.jpg")
    for path in library.iterdir():
        os.utime(path, (1_780_000_000, 1_780_000_000))
    monkeypatch.setenv("CARDINAL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(indexer, "load_default_embedder", ScreenshotEmbedder)
    assert cli.main(["index", str(library)]) == 0
    rows = lance.dataset(str(tmp_path / "home" / "index" / "2026.lance")).to_table().to_pylist()
    still = by_name(rows, "VIDEO-2026-12-31-party_preview.jpeg")
    assert still["label"] == "screenshot" and not still["excluded"]
    assert by_name(rows, "plain.jpg")["exclude_reason"] == "screenshot"


def test_include_survives_reindex(indexed, capsys):
    """`cardinal include` is stored in overrides.json, so even a rebuilt index keeps it."""
    import shutil

    shot = by_name(indexed["rows"], "shot.jpg")["path"]
    assert cli.main(["include", shot]) == 0
    overrides = indexed["home"] / "overrides.json"
    assert shot in overrides.read_text()

    # Delete the index itself and re-read every file: the choice comes from overrides.json.
    shutil.rmtree(indexed["home"] / "index")
    assert cli.main(["index", "--full", str(indexed["library"])]) == 0
    rows = lance.dataset(str(indexed["home"] / "index" / "2026.lance")).to_table().to_pylist()
    row = by_name(rows, "shot.jpg")
    assert row["user_included"] and not row["excluded"]
    assert by_name(rows, "screen.png")["excluded"]  # others keep the default
    capsys.readouterr()


def test_index_burst_is_one_moment_and_rerun_is_incremental(tmp_path, monkeypatch, capsys):
    """9 near-identical shots in the same second, through the real indexer."""
    import numpy as np
    from PIL import Image
    from test_cardinal_synthetic import _camera_exif

    library = tmp_path / "burst"
    library.mkdir()
    rng = np.random.default_rng(0)
    base = rng.integers(0, 200, (300, 400, 3)).astype(np.int16)
    for i in range(9):
        jitter = rng.integers(-3, 4, base.shape)
        pixels = np.clip(base + jitter, 0, 255).astype(np.uint8)
        Image.fromarray(pixels).save(library / f"b{i}.jpg", exif=_camera_exif("2026:05:01 12:00:00"))
    Image.fromarray(pixels).save(library / "b8_copy.jpg", exif=_camera_exif("2026:05:01 12:00:00"))
    (library / "b8_copy.jpg").write_bytes((library / "b8.jpg").read_bytes())  # exact copy
    monkeypatch.setenv("CARDINAL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(indexer, "load_default_embedder", FakeEmbedder)

    first = indexer.run_index(library)
    rows = lance.dataset(str(tmp_path / "home" / "index" / "2026.lance")).to_table().to_pylist()
    assert first["moments"] == 1
    assert first["duplicates"]["exact_sha256"] == 1
    kept = [r for r in rows if r["duplicate_of"] is None]
    assert sum(r["moment_representative"] for r in kept) == 1
    assert {r["duplicate_type"] for r in rows} <= {None, "exact_sha256", "near_phash"}

    second = indexer.run_index(library)
    assert second["reused"] == 10 and second["moments"] == 1
    capsys.readouterr()
