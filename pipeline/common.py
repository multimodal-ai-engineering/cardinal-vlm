"""Shared helpers for pipeline stages: config, image facts, stats, removed-item grids."""

import hashlib
import io
import json
import math
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import imagehash
import yaml
from PIL import Image, ImageDraw

STAGE_TAGS = {
    "ingest": "raw",
    "validate": "validated",
    "dedup": "deduped",
    "decontaminate": "decontaminated",
    "score": "scored",
}

# Stage 6 writes four variants of the dataset, each a tagged version.
VARIANTS = ["v_raw", "v_dedup", "v_dedup_filter", "v_dedup_filter_mix"]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Image facts
# ---------------------------------------------------------------------------


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def encode_jpeg(image: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def decode_image(data: bytes) -> Image.Image:
    """Fully decode image bytes. Raises on corrupt or truncated files."""
    image = Image.open(io.BytesIO(data))
    image.load()  # Image.open is lazy; load() forces a full decode
    return image


def normalize_image(
    data: bytes, max_side: int, quality: int, max_pixels: int | None = None
) -> tuple[bytes, int, int]:
    """Shrink so the longer side is at most `max_side` (and, if given, the area at
    most `max_pixels`), re-encode as JPEG.

    `max_pixels` is for v0.3 documents (configs/pipeline_v03_docs.yaml): the
    tiler spends a budget of tiles, not a longest side, so a 600 x 3000 table
    is kept at full size while a 4000 x 3000 scan is shrunk to the budget.

    Returns (new bytes, original width, original height). Always re-encodes,
    so the same input gives the same bytes and sha256 on every machine with
    the same Pillow version. Eval images go through this function too, so an
    exact copy of an eval image still matches by sha256 after resizing.
    Raises if the bytes do not decode.
    """
    image = decode_image(data)
    width, height = image.size
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)  # only ever shrinks
    if max_pixels and image.width * image.height > max_pixels:
        f = math.sqrt(max_pixels / (image.width * image.height))
        image.thumbnail((int(image.width * f), int(image.height * f)), Image.Resampling.LANCZOS)
    return encode_jpeg(image, quality), width, height


def phash_hex(image: Image.Image) -> str:
    return str(imagehash.phash(image))


def image_facts(data: bytes) -> dict:
    """sha256, pHash and size for one encoded image. Undecodable files get nulls."""
    facts = {"sha256": sha256_hex(data), "phash": None, "width": None, "height": None}
    try:
        image = decode_image(data)
    except Exception:  # noqa: BLE001 - any decode failure means "corrupt"; validate drops it
        return facts
    facts["width"], facts["height"] = image.size
    facts["phash"] = phash_hex(image)
    return facts


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------


def git_commit() -> str:
    # Remote runs (Modal) have no .git; the launcher passes the commit in.
    if os.environ.get("CARDINAL_COMMIT"):
        return os.environ["CARDINAL_COMMIT"]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "none"  # no commits yet


def stage_dir(cfg: dict, stage: str) -> Path:
    path = Path(cfg["runs_dir"]) / stage
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_stats(cfg: dict, stage: str, stats: dict, removed: list[dict], images=None) -> dict:
    """Write stats.json, removed.jsonl and removed.png for one stage. Returns the stats.

    `images` is a `lance_io.ImageStore`; the grid fetches only the bytes it shows.
    """
    out = stage_dir(cfg, stage)
    stats = {
        "stage": stage,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "commit": git_commit(),
        "seed": cfg.get("seed"),
        "dataset_uri": cfg["dataset_uri"],
        "images_uri": cfg["images_uri"],
        **stats,
        "removed_by_reason": dict(Counter(r["reason"] for r in removed)),
        "injected_removed": dict(Counter(r["injected"] for r in removed if r.get("injected"))),
        "config": cfg.get(stage, {}),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    with open(out / "removed.jsonl", "w") as f:
        f.writelines(
            json.dumps({k: r.get(k) for k in ("id", "reason", "match", "injected")}) + "\n"
            for r in removed
        )
    save_removed_grid(removed, out / "removed.png", images)
    return stats


def removal(row: dict, reason: str, match: str | None = None) -> dict:
    """One removed row: what we log, plus the image key for the grid."""
    return {
        "id": row["id"],
        "reason": reason,
        "match": match,
        "injected": row.get("injected"),
        "sha256": row.get("sha256"),
    }


# ---------------------------------------------------------------------------
# Removed-items grid (used by Unit 8)
# ---------------------------------------------------------------------------

TILE = 96
LABEL_HEIGHT = 14
COLUMNS = 6


def thumbnail(data: bytes) -> Image.Image:
    try:
        image = decode_image(data).convert("RGB")
    except Exception:  # noqa: BLE001
        image = Image.new("RGB", (TILE, TILE), (90, 90, 90))
        ImageDraw.Draw(image).text((8, TILE // 2 - 6), "undecodable", fill=(255, 255, 255))
        return image
    image.thumbnail((TILE, TILE))
    return image


def pick_for_grid(removed: list[dict], limit: int) -> list[dict]:
    """Take items round-robin across reasons so rare reasons still show up."""
    by_reason: dict[str, list[dict]] = {}
    for r in removed:
        by_reason.setdefault(r["reason"], []).append(r)
    picked = []
    while len(picked) < limit and any(by_reason.values()):
        for items in by_reason.values():
            if items and len(picked) < limit:
                picked.append(items.pop(0))
    return picked


def save_removed_grid(removed: list[dict], path: Path, images, limit: int = 24) -> None:
    items = pick_for_grid(removed, limit)
    datas = images.get([item["sha256"] for item in items]) if items else []
    rows = max(1, -(-len(items) // COLUMNS))
    grid = Image.new("RGB", (COLUMNS * TILE, rows * (TILE + LABEL_HEIGHT)), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    if not items:
        draw.text((8, 8), "nothing removed", fill=(0, 0, 0))
    for i, (item, data) in enumerate(zip(items, datas, strict=True)):
        x, y = (i % COLUMNS) * TILE, (i // COLUMNS) * (TILE + LABEL_HEIGHT)
        thumb = thumbnail(data)
        grid.paste(thumb, (x + (TILE - thumb.width) // 2, y + (TILE - thumb.height) // 2))
        draw.text((x + 2, y + TILE), item["reason"][:16], fill=(0, 0, 0))
    grid.save(path)
