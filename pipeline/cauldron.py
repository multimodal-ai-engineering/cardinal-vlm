"""Stage-2 QA rows from The Cauldron (HuggingFaceM4/the_cauldron).

The Cauldron stores each image inside its parquet rows, so there is nothing
to download per image: this module reads the parquet files of one subset,
samples rows, normalizes each image like fetch.py does and writes

- image shards in the fetch.py format (keys `cauldron_<subset>/<row index>`)
- a catalog file of rows (catalog.CATALOG_SCHEMA) that point at them

A row keeps all its (user, assistant) turns, up to `max_turns`. Rows without
exactly one image are skipped and counted: the pipeline handles one image per
row. In the Nov 25 run, all 7,619 `multihiertt` rows had several images and
all 70,000 `clevr_math` rows had a null image, so both subsets give no rows.
"""

import json
import random
import time
from pathlib import Path

import pyarrow.parquet as pq

from pipeline.catalog import write_catalog
from pipeline.fetch import shard_record, write_shard


def total_rows(paths: list[str]) -> int:
    return sum(pq.ParquetFile(p).metadata.num_rows for p in paths)


def iter_rows(paths: list[str]):
    """Yield (global row index, row dict) across the subset's parquet files in order."""
    index = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["images", "texts"]):
            for row in batch.to_pylist():
                yield index, row
                index += 1


def single_image(row: dict) -> bytes | None:
    images = row["images"] or []
    if len(images) != 1 or not images[0] or not images[0].get("bytes"):
        return None
    return images[0]["bytes"]


def build(subset: dict, paths: list[str], cfg: dict) -> dict:
    """Sample `subset['rows']` rows (all when null), write shards and the catalog file."""
    start = time.time()
    ccfg = cfg["catalog"]
    name = f"cauldron_{subset['name']}"
    n_total = total_rows(paths)
    wanted = subset.get("rows")
    picked = set(range(n_total))
    if wanted is not None and wanted < n_total:
        picked = set(random.Random(cfg["seed"]).sample(range(n_total), wanted))

    rows, records, skipped = [], [], 0
    shard_paths = []

    def flush():
        path = f"{ccfg['shards_dir']}/{name}/{len(shard_paths):05d}.parquet"
        write_shard(records, Path(path))
        for row in rows[len(rows) - len(records) :]:  # the rows of these records
            row["image_shard"] = path
        shard_paths.append(path)
        records.clear()

    for index, raw in iter_rows(paths):
        if index not in picked:
            continue
        data = single_image(raw)
        if data is None:
            skipped += 1
            continue
        key = f"{name}/{index:07d}"
        turns = [[t["user"], t["assistant"]] for t in raw["texts"]][: ccfg["max_qa_turns"]]
        records.append(shard_record(key, data, ccfg["max_side"], ccfg["jpeg_quality"]))
        rows.append(
            {
                "id": key,
                "source": name,
                "source_id": index,
                "text": None,  # no caption: QA only
                "captions": [],
                "qa": json.dumps(turns),
                "license": subset["license"],
                "license_url": None,
                "url": f"hf://datasets/HuggingFaceM4/the_cauldron@{ccfg['cauldron_revision']}/{subset['name']}",
                "image_key": key,
            }
        )
        if len(records) == ccfg["shard_size"]:
            flush()
    if records:
        flush()
    write_catalog(rows, f"{ccfg['dir']}/{name}.parquet")
    return {
        "subset": subset["name"],
        "rows_in_subset": n_total,
        "rows_sampled": len(picked),
        "rows_written": len(rows),
        "rows_skipped_not_one_image": skipped,
        "qa_turns": sum(len(json.loads(r["qa"])) for r in rows),
        "shards": len(shard_paths),
        "seconds": round(time.time() - start, 1),
    }
