"""lnqa (vikhyatk/lnqa): QA over Localized Narratives images, matched back to our licensed images.

lnqa rows carry an image and QA turns (Mixtral-8x7B over human narratives,
CC BY 4.0) but no image id. Localized Narratives covers Open Images, COCO,
Flickr30k and ADE20k, and only the first two are licensed for us (stage-1
rules: Open Images CC BY 2.0, COCO license ids 4, 5, 7, 8). So an lnqa row
is kept only if its image is one we already hold under those rules:

1. scan: for each lnqa parquet file, normalize every image like fetch.py and
   record its pHash and size (no bytes kept).
2. match: a row matches an image in our shards (stage-1 Open Images and
   license-filtered COCO) when the pHashes differ by at most
   `max_distance` bits and the aspect ratios by at most `max_aspect_diff`.
   Unmatched rows are dropped (unknown license). A matched row adds its
   turns to that image's row and uses our copy of the image, so its license
   and attribution are the ones stage 1 recorded.
"""

import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.common import decode_image, normalize_image, phash_hex
from pipeline.dedup import chunk_bounds
from pipeline.fetch import read_shard

SCAN_SCHEMA = pa.schema(
    [
        pa.field("file", pa.string()),
        pa.field("index", pa.int64()),
        pa.field("phash", pa.string()),
        pa.field("width", pa.int32()),
        pa.field("height", pa.int32()),
        pa.field("qa", pa.string()),
    ]
)


def scan_file(path: str, out_path: str, max_side: int, quality: int) -> dict:
    start, records, failed = time.time(), [], 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["image", "qa"]):
        for i, row in enumerate(batch.to_pylist(), start=len(records) + failed):
            try:
                data, _, _ = normalize_image(row["image"]["bytes"], max_side, quality)
                image = decode_image(data)
            except Exception:  # noqa: BLE001 - an undecodable lnqa image cannot be matched
                failed += 1
                continue
            turns = [[t["question"], t["answer"]] for t in row["qa"]]
            records.append(
                {"file": Path(path).name, "index": i, "phash": phash_hex(image),
                 "width": image.width, "height": image.height, "qa": json.dumps(turns)}
            )  # fmt: skip
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records, schema=SCAN_SCHEMA), out_path)
    return {"file": Path(path).name, "rows": len(records), "undecodable": failed,
            "seconds": round(time.time() - start, 1)}  # fmt: skip


def pool(shard_paths: list[str]) -> list[dict]:
    """key, pHash and size of every image in the given shards (no bytes)."""
    out = []
    for path in shard_paths:
        for rec in read_shard(path, with_bytes=False):
            if rec["phash"]:
                out.append({k: rec[k] for k in ("key", "phash", "width", "height")})
    return out


def match(scans: list[dict], images: list[dict], max_distance: int, max_aspect_diff: float) -> dict:
    """lnqa scan rows -> {image key: turns}. Each image takes the first lnqa row that matches."""
    chunks = chunk_bounds(max_distance + 1)
    buckets: list[dict[int, list[int]]] = [{} for _ in chunks]
    hashes = [int(im["phash"], 16) for im in images]
    for pos, h in enumerate(hashes):
        for bucket, (shift, width) in zip(buckets, chunks, strict=True):
            bucket.setdefault((h >> shift) & ((1 << width) - 1), []).append(pos)

    matched: dict[str, list] = {}
    for scan in scans:
        h = int(scan["phash"], 16)
        aspect = scan["width"] / scan["height"]
        candidates = {
            p for bucket, (shift, width) in zip(buckets, chunks, strict=True)
            for p in bucket.get((h >> shift) & ((1 << width) - 1), ())
        }  # fmt: skip
        close = sorted(
            p for p in candidates
            if (hashes[p] ^ h).bit_count() <= max_distance
            and abs(images[p]["width"] / images[p]["height"] - aspect) <= max_aspect_diff * aspect
        )  # fmt: skip
        if close and images[close[0]]["key"] not in matched:
            matched[images[close[0]]["key"]] = json.loads(scan["qa"])
    return matched
