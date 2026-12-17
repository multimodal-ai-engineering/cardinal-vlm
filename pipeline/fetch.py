"""Stage 0 for the full run: download and normalize images into shard files.

The sample run downloads its 2,000 COCO images inside ingest (coco.py). The
full run has about 250k images, so the download runs first, in parallel, on
Modal (scripts/modal_pipeline.py), and ingest reads the results.

One shard is a Parquet file of up to `shard_size` images:

    key, image, sha256, phash, width, height, orig_sha256, orig_width, orig_height

- `key` names the image (for example `open_images/011e7e629fb9ae7b`). Rows in
  a catalog (catalog.py) point at images by key, so stage 1 and stage 2 share
  one download of each image.
- `image` holds the normalized bytes: longer side at most `max_side`, JPEG at
  `quality` (common.normalize_image). Hashes and sizes describe these bytes,
  computed by the same `image_facts` as the sample run.
- `orig_*` describe the downloaded file.
- A file that does not decode is stored as downloaded, with null pHash and
  size, so validate drops it as `corrupt` and the removal is counted there.
- A download that fails three times has no row. Ingest counts it.

Shards are written once. A shard file that exists is complete, because it is
written under a temporary name and renamed at the end, so a re-run skips it.
"""

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.common import image_facts, normalize_image, sha256_hex

SHARD_SCHEMA = pa.schema(
    [
        pa.field("key", pa.string(), nullable=False),
        pa.field("image", pa.binary()),
        pa.field("sha256", pa.string()),
        pa.field("phash", pa.string()),
        pa.field("width", pa.int32()),
        pa.field("height", pa.int32()),
        pa.field("orig_sha256", pa.string()),
        pa.field("orig_width", pa.int32()),
        pa.field("orig_height", pa.int32()),
    ]
)


def download(url: str, timeout: float = 30.0, tries: int = 3) -> bytes | None:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except OSError:
            time.sleep(1 + attempt)
    return None


def shard_record(
    key: str, data: bytes, max_side: int, quality: int, max_pixels: int | None = None
) -> dict:
    """Normalize one downloaded file and describe it."""
    record = {"key": key, "orig_sha256": sha256_hex(data)}
    try:
        stored, record["orig_width"], record["orig_height"] = normalize_image(
            data, max_side, quality, max_pixels
        )
    except Exception:  # noqa: BLE001 - keep the bad bytes; validate drops them as corrupt
        stored, record["orig_width"], record["orig_height"] = data, None, None
    record["image"] = stored
    record.update(image_facts(stored))
    return record


def write_shard(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    table = pa.Table.from_pylist(records, schema=SHARD_SCHEMA)
    pq.write_table(table, tmp, compression="none")  # JPEG bytes do not compress
    tmp.rename(path)


def fetch_shard(items: list[dict], path: Path, max_side: int, quality: int, workers: int) -> dict:
    """Download `items` ({key, url}) into one shard file. Returns counts."""
    if path.exists():
        return {"shard": str(path), "skipped": True}
    start = time.time()

    def one(item: dict) -> dict | None:
        data = download(item["url"])
        return None if data is None else shard_record(item["key"], data, max_side, quality)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, items))
    records = [r for r in results if r is not None]
    write_shard(records, path)
    failed = [item["key"] for item, r in zip(items, results, strict=True) if r is None]
    return {
        "shard": str(path),
        "items": len(items),
        "written": len(records),
        "download_failed": failed,
        "undecodable": sum(r["phash"] is None for r in records),
        "bytes": sum(len(r["image"]) for r in records),
        "seconds": round(time.time() - start, 1),
    }


def read_shard(path: str | Path, keys: set[str] | None = None, with_bytes: bool = True):
    """Yield shard records as dicts, optionally only those whose key is in `keys`."""
    columns = None if with_bytes else [f.name for f in SHARD_SCHEMA if f.name != "image"]
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=256, columns=columns):
        for record in batch.to_pylist():
            if keys is None or record["key"] in keys:
                yield record


# ---------------------------------------------------------------------------
# Shard plan
# ---------------------------------------------------------------------------


def plan_shards(items: list[dict], shards_dir: str, shard_size: int) -> list[dict]:
    """Split {key, url} items into shards, grouped by the key prefix (the source).

    Sorted by key, so the same items always give the same shards.
    """
    by_prefix: dict[str, list[dict]] = {}
    for item in sorted(items, key=lambda it: it["key"]):
        by_prefix.setdefault(item["key"].split("/")[0], []).append(item)
    shards = []
    for prefix, group in sorted(by_prefix.items()):
        for n, start in enumerate(range(0, len(group), shard_size)):
            path = f"{shards_dir}/{prefix}/{n:05d}.parquet"
            shards.append({"path": path, "items": group[start : start + shard_size]})
    return shards


def write_index(shards: list[dict], path: str) -> None:
    """key -> shard path, so ingest opens only the shards it needs."""
    index = {item["key"]: s["path"] for s in shards for item in s["items"]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(index))


def read_index(path: str) -> dict[str, str]:
    return json.loads(Path(path).read_text())
