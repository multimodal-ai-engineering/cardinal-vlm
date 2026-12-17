"""Stage 1: ingest.

Collects rows from every source, adds the injected test rows, computes sha256,
pHash and size for each image, then writes two things:

- the image bytes, once per distinct sha256, to the images table (tag `images`)
- the rows, with the sha256 key and no bytes, as the `raw` version

This is the only stage that writes image bytes.

Two ways in:
- sample (no `ingest.catalogs` in the config): download the COCO sample and
  build Track A scenes here, as below.
- full run (`ingest.catalogs` set): rows come from catalog files
  (catalog.py, cauldron.py) and image bytes from fetch.py shards, which
  already hold the normalized bytes and their hashes. The bytes are streamed
  into the images table one shard at a time. Rows whose image download failed
  are counted (`rows_missing_image`) and left out.

    uv run python -m pipeline.ingest --config configs/pipeline.yaml --coco-sample 2000
"""

import argparse
import time
from collections import Counter

from pipeline import catalog, coco, fetch, inject, sources
from pipeline.common import STAGE_TAGS, image_facts, load_config, write_stats
from pipeline.lance_io import ImageStore, write_images, write_images_stream, write_rows

STAGE = "ingest"


def collect_rows(cfg: dict) -> list[dict]:
    rows = sources.track_a_rows(cfg[STAGE]["track_a_count"])
    coco_images = coco.fetch_sample(cfg["coco"], "train", cfg[STAGE]["coco_sample"], cfg["seed"])
    rows += [sources.coco_row(im) for im in coco_images]
    for row in rows:
        row["injected"] = None
    return rows


def add_image_facts(rows: list[dict]) -> None:
    for row in rows:
        row.update(image_facts(row["image"]))


# Columns a shard record gives each row that points at it.
SHARD_FACTS = ["sha256", "phash", "width", "height", "orig_sha256", "orig_width", "orig_height"]


def image_batches(rows: list[dict], facts: dict):
    """Yield image-table rows shard by shard, recording each key's facts in `facts`."""
    first_row = {}
    for row in rows:
        first_row.setdefault(row["image_key"], row)
    for shard in sorted({r["image_shard"] for r in rows}):
        batch = []
        for rec in fetch.read_shard(shard, keys=set(first_row)):
            facts[rec["key"]] = {k: rec[k] for k in SHARD_FACTS}
            row = first_row[rec["key"]]
            batch.append(
                {k: rec[k] for k in ("sha256", "image", "width", "height")}
                | {"source": row["source"], "license": row["license"], "url": row["url"]}
            )
        yield batch


def run_catalog(cfg: dict) -> dict:
    start = time.time()
    rows = catalog.read_catalogs(cfg[STAGE]["catalogs"])
    facts: dict[str, dict] = {}
    images_ds, images_written, repeats = write_images_stream(
        image_batches(rows, facts), cfg["images_uri"]
    )
    kept = []
    for row in rows:
        if row["image_key"] in facts:
            row.update(facts[row["image_key"]])
            row["injected"] = None
            kept.append(row)
    missing = Counter(r["source"] for r in rows if r["image_key"] not in facts)

    ds = write_rows(kept, cfg["dataset_uri"], STAGE_TAGS[STAGE])
    stats = {
        "input_version": None,
        "output_version": ds.version,
        "output_tag": STAGE_TAGS[STAGE],
        "catalogs": cfg[STAGE]["catalogs"],
        "images_version": images_ds.version,
        "images_written": images_written,
        "image_repeats_not_stored": repeats,
        "catalog_rows": len(rows),
        "rows_missing_image": dict(missing),
        "rows_in": len(kept),
        "rows_out": len(kept),
        "rows_by_source": dict(Counter(r["source"] for r in kept)),
        **catalog.counts(kept),
        "seconds": round(time.time() - start, 2),
    }
    return write_stats(cfg, STAGE, stats, removed=[], images=ImageStore(cfg["images_uri"]))


def run(cfg: dict) -> dict:
    if cfg[STAGE].get("catalogs"):
        return run_catalog(cfg)
    start = time.time()
    rows = collect_rows(cfg)
    eval_rows = sources.eval_image_rows(cfg)
    rows += inject.all_bait(rows, eval_rows, sources.eval_captions(cfg), cfg)
    add_image_facts(rows)

    images_ds, repeats = write_images(rows, cfg["images_uri"])
    ds = write_rows(rows, cfg["dataset_uri"], STAGE_TAGS[STAGE])
    stats = {
        "input_version": None,
        "output_version": ds.version,
        "output_tag": STAGE_TAGS[STAGE],
        "images_version": images_ds.version,
        "images_written": images_ds.count_rows(),
        "image_repeats_not_stored": repeats,
        "rows_in": len(rows),
        "rows_out": len(rows),
        "rows_by_source": dict(Counter(r["source"] for r in rows)),
        "injected": dict(Counter(r["injected"] for r in rows if r["injected"])),
        "seconds": round(time.time() - start, 2),
    }
    return write_stats(cfg, STAGE, stats, removed=[], images=ImageStore(cfg["images_uri"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: ingest sources into Lance.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--coco-sample", type=int, help="number of COCO train images")
    parser.add_argument("--track-a", type=int, help="number of Track A scenes")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.coco_sample is not None:
        cfg[STAGE]["coco_sample"] = args.coco_sample
    if args.track_a is not None:
        cfg[STAGE]["track_a_count"] = args.track_a
    stats = run(cfg)
    print(
        f"ingest: {stats['rows_out']} rows -> {cfg['dataset_uri']} (v{stats['output_version']}, tag raw)"
    )


if __name__ == "__main__":
    main()
