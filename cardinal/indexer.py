"""`cardinal index <folder>`: read every photo and video once and store what we learn.

Files already in the index with the same path and sha256 keep their row (pass
`--full` to re-read everything, for example after a filter change).

Per item: metadata, hashes, a quality score, a SigLIP embedding and zero-shot labels.
Items go through in small batches so memory stays flat on an 8 GB laptop.
"""

import json
import resource
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from cardinal import filters, media, moments, paths, quality, store
from cardinal.embed import ZERO_SHOT_LABELS, zero_shot
from cardinal.hashing import phash, sha256_file

BATCH_SIZE = 8
# Decode JPEGs at reduced size: SigLIP needs 224 px and quality uses 512 px.
DECODE_SIDE = 768


@dataclass
class Prepared:
    info: media.MediaInfo
    image: object  # small RGB PIL image
    sha256: str
    phash: str
    quality: dict


def load_default_embedder():
    """Verify the pinned SigLIP files, then load them. Tests replace this function."""
    from cardinal import model_setup
    from cardinal.embed import load_siglip

    problems = model_setup.verify()
    if problems:
        raise SystemExit("SigLIP is not set up (" + "; ".join(problems) + "). "
                         "Run `cardinal setup` first.")
    return load_siglip(model_setup.local_model_dir())


def load_small_image(info: media.MediaInfo):
    from PIL import Image, ImageOps

    if info.media_type == "video":
        frame = media.video_middle_frame(info.path, info.duration_s)
        frame.thumbnail((DECODE_SIDE, DECODE_SIDE))
        return frame
    with Image.open(info.path) as image:
        image.draft("RGB", (DECODE_SIDE, DECODE_SIDE))  # JPEG only; no-op otherwise
        image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((DECODE_SIDE, DECODE_SIDE))
    return image


def prepare(path: Path, sha256: str | None = None) -> Prepared:
    info = media.read_info(path)
    image = load_small_image(info)
    return Prepared(info, image, sha256 or sha256_file(path), phash(image),
                    quality.quality(image))


def previous_rows(dim: int) -> dict[tuple[str, str], dict]:
    """Rows already in the index, keyed by (path, sha256), for an incremental run.

    A file whose path and bytes are unchanged keeps its row, so it is not decoded or
    embedded again. Rows from a different embedding size (another model) are not reused.
    """
    reuse = {}
    for uri in store.year_tables():
        for row in store.read_table(uri).to_pylist():
            if len(row["embedding"] or ()) == dim:
                reuse[(row["path"], row["sha256"])] = row
    return reuse


def to_row(item: Prepared, embedding: np.ndarray, probs: dict, user_included: set) -> dict:
    info = item.info
    has_camera = bool(info.camera_make or info.camera_model)
    screen_like = filters.screen_like_metadata(has_camera, info.width, info.height)
    reason = filters.exclusion_reason(
        info.exif_says_screenshot, info.file_format, has_camera, screen_like, probs,
        info.media_type, name=info.path.name,
        # Set by the Photos library reader (photos_library.py) when it exists.
        library_says_screen_recording=bool(info.extra.get("is_screen_recording")),
    )
    included = str(info.path) in user_included
    top = max(probs, key=probs.get)
    return {
        "path": str(info.path),
        "year": info.captured_at.year,
        "media_type": info.media_type,
        "file_format": info.file_format,
        "captured_at": info.captured_at,
        "time_source": info.time_source,
        "gps_lat": info.gps_lat,
        "gps_lon": info.gps_lon,
        "width": info.width,
        "height": info.height,
        "duration_s": info.duration_s,
        "sha256": item.sha256,
        "phash": item.phash,
        "is_preview": filters.is_preview(info.path.stem, info.media_type, info.width, info.height),
        "camera_make": info.camera_make,
        "camera_model": info.camera_model,
        "screen_like": screen_like,
        "sharpness": item.quality["sharpness"],
        "exposure": item.quality["exposure"],
        "quality": item.quality["quality"],
        "label": top,
        "label_prob": probs[top],
        "excluded": reason is not None and not included,
        "exclude_reason": reason,
        "user_included": included,
        "embedding": embedding.astype(np.float32).tolist(),
    }


def embed_batch(embedder, batch: list[Prepared], label_emb: np.ndarray):
    image_emb = embedder.embed_images([item.image for item in batch])
    probs = zero_shot(image_emb, label_emb, embedder.logit_scale, embedder.logit_bias)
    names = list(ZERO_SHOT_LABELS)
    return image_emb, [dict(zip(names, map(float, row))) for row in probs]


def run_index(folder: Path, embedder=None, out=None, full: bool = False) -> dict:
    out = out or sys.stdout
    started = time.perf_counter()
    folder = folder.expanduser().resolve()
    files = media.walk(folder)
    embedder = embedder or load_default_embedder()
    label_emb = embedder.embed_texts(list(ZERO_SHOT_LABELS.values()))
    user_included = store.user_included_paths()
    reuse = {} if full else previous_rows(embedder.dim)
    loaded = time.perf_counter()

    rows, unreadable, reused = [], 0, 0
    for start in range(0, len(files), BATCH_SIZE):
        batch = []
        for path in files[start:start + BATCH_SIZE]:
            try:
                sha = sha256_file(path)
                old = reuse.get((str(path), sha))
                if old is not None:
                    included = str(path) in user_included
                    rows.append({**old, "user_included": included,
                                 "excluded": old["exclude_reason"] is not None and not included})
                    reused += 1
                    continue
                batch.append(prepare(path, sha))
            # A broken file should not stop the whole library.
            except (OSError, ValueError, subprocess.CalledProcessError):
                unreadable += 1
        if not batch:
            continue
        image_emb, probs = embed_batch(embedder, batch, label_emb)
        rows.extend(to_row(i, e, p, user_included) for i, e, p in zip(batch, image_emb, probs))
        print(f"\r  {min(start + BATCH_SIZE, len(files))}/{len(files)}", end="", file=out)
    print(file=out)
    embedded = time.perf_counter()

    by_year: dict[int, list[dict]] = {}
    for row in rows:
        by_year.setdefault(row["year"], []).append(row)
    versions = {y: store.write_year(y, r, embedder.dim, folder) for y, r in by_year.items()}
    # Duplicates and moments look across the whole year, other folders included.
    grouped = {y: moments.write_moments(paths.year_table(y)) for y in by_year}

    stats = summarize(rows, unreadable)
    stats["reused"] = reused
    stats["versions"] = {y: grouped[y]["version"] for y in by_year}
    stats["write_versions"] = versions
    stats["duplicates"] = {kind: sum(g[kind] for g in grouped.values())
                           for kind in ("exact_sha256", "near_phash")}
    stats["moments"] = sum(g["moments"] for g in grouped.values())
    stats["seconds"] = {
        "load_model": round(loaded - started, 2),
        "read_and_embed": round(embedded - loaded, 2),
        "write": round(time.perf_counter() - embedded, 2),
        "total": round(time.perf_counter() - started, 2),
    }
    stats["peak_rss_mb"] = round(peak_rss_mb(), 1)
    record_stats(stats)
    print_summary(stats, out)
    return stats


def summarize(rows: list[dict], unreadable: int) -> dict:
    """Aggregate counts only. No paths, so the stats file is safe to keep and share."""
    total = len(rows)
    exif = sum(r["time_source"] in ("exif", "video_tag") for r in rows)
    return {
        "items": total,
        "photos": sum(r["media_type"] == "photo" for r in rows),
        "videos": sum(r["media_type"] == "video" for r in rows),
        "video_previews": sum(r["media_type"] == "video_preview" for r in rows),
        "preview_only": sum(r["is_preview"] for r in rows),
        "excluded": dict(Counter(r["exclude_reason"] for r in rows if r["excluded"])),
        "user_included": sum(r["user_included"] for r in rows),
        "metadata_time": exif,
        "metadata_time_coverage": round(exif / total, 3) if total else 0.0,
        "with_gps": sum(r["gps_lat"] is not None for r in rows),
        "unreadable": unreadable,
        "years": dict(Counter(r["year"] for r in rows)),
    }


def peak_rss_mb() -> float:
    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1 << 20) if sys.platform == "darwin" else peak / 1024


def record_stats(stats: dict) -> None:
    run_dir = paths.runs_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    entry = {"command": "index", "at": datetime.now().isoformat(timespec="seconds"), **stats}
    with open(run_dir / "index.jsonl", "a") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


def print_summary(stats: dict, out) -> None:
    excluded = stats["excluded"]
    lines = [
        (f"Indexed {stats['items']} items ({stats['photos']} photos, {stats['videos']} videos,"
         f" {stats['video_previews']} video previews)"),
        f"  preview-only:      {stats['preview_only']}",
        f"  excluded:          {sum(excluded.values())}"
        + (" (" + ", ".join(f"{k} {v}" for k, v in sorted(excluded.items())) + ")"
           if excluded else ""),
        (f"  capture time from metadata: {stats['metadata_time']}/{stats['items']}"
         f" ({stats['metadata_time_coverage']:.0%}); rest from file mtime"),
        (f"  duplicates:        {sum(stats['duplicates'].values())}"
         f" (exact {stats['duplicates']['exact_sha256']},"
         f" near {stats['duplicates']['near_phash']}); moments: {stats['moments']}"),
        f"  unreadable:        {stats['unreadable']}",
        f"  unchanged, reused: {stats['reused']}",
        (f"  time:              {stats['seconds']['total']} s"
         f" (model {stats['seconds']['load_model']} s,"
         f" read+embed {stats['seconds']['read_and_embed']} s)"),
        f"  peak memory:       {stats['peak_rss_mb']} MB",
        "Run `cardinal excluded` to see excluded items.",
    ]
    print("\n".join(lines), file=out)
