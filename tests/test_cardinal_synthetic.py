"""Synthetic media for Cardinal tests (helpers only, no tests). Nothing comes from a real library."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

DIM = 16


class FakeEmbedder:
    """Stands in for SigLIP: deterministic vectors, near-uniform label scores."""

    dim = DIM
    logit_scale = 1.0
    logit_bias = 0.0

    def embed_images(self, images):
        out = []
        for image in images:
            pixels = np.asarray(image.resize((4, 4)), dtype=np.float32).ravel()[:DIM]
            out.append(pixels + 1.0)
        out = np.stack(out)
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def embed_texts(self, texts):
        rng = np.random.default_rng(0)
        out = rng.normal(size=(len(texts), DIM)).astype(np.float32)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def _noise_image(width, height, seed):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8))


def _camera_exif(when="2026:03:14 09:26:53", gps=True, comment=None):
    exif = Image.Exif()
    exif[271] = "SyntheticCam"
    exif[272] = "Model 1"
    sub = exif.get_ifd(0x8769)
    sub[36867] = when
    if comment:
        sub[37510] = b"ASCII\x00\x00\x00" + comment.encode()
    if gps:
        g = exif.get_ifd(0x8825)
        g[1], g[2] = "N", (10.0, 30.0, 0.0)
        g[3], g[4] = "W", (20.0, 15.0, 0.0)
    return exif


def make_library(root: Path) -> dict:
    """Write a small synthetic library and return the expected counts."""
    (root / "03").mkdir(parents=True)
    (root / ".hidden").mkdir()

    _noise_image(2400, 1800, 1).save(root / "03" / "full.jpg", exif=_camera_exif())
    _noise_image(800, 600, 2).save(root / "03" / "thumb.jpg", exif=_camera_exif(gps=False))
    _noise_image(2400, 1800, 3).save(root / "03" / "img_preview.jpeg", exif=_camera_exif(gps=False))
    no_exif = root / "03" / "no_exif.jpg"
    _noise_image(2000, 1500, 4).save(no_exif)
    os.utime(no_exif, (1_780_000_000, 1_780_000_000))  # a 2026 mtime
    # iOS-style screenshot: camera-less JPEG with "Screenshot" in UserComment.
    shot = Image.Exif()
    shot.get_ifd(0x8769)[36867] = "2026:03:15 10:00:00"
    shot.get_ifd(0x8769)[37510] = b"ASCII\x00\x00\x00Screenshot"
    _noise_image(1179, 2556, 5).save(root / "03" / "shot.jpg", exif=shot)
    # Screen-sized PNG with no camera EXIF.
    _noise_image(1920, 1080, 6).save(root / "03" / "screen.png")
    _noise_image(100, 100, 7).save(root / ".hidden" / "skip.jpg")
    _noise_image(100, 100, 8).save(root / "03" / ".dotfile.jpg")
    (root / "03" / "notes.txt").write_text("not media")

    videos = 0
    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=3:size=320x240:rate=10",
                "-metadata",
                "creation_time=2026-03-16T12:00:00Z",
                "-pix_fmt",
                "yuv420p",
                str(root / "03" / "clip.mp4"),
            ],
            check=True,
        )
        videos = 1
    return {"photos": 6, "videos": videos, "excluded_screenshot": 2}
