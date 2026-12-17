"""Rows for the full run, built from annotation and metadata files only.

The sample run builds its rows inside ingest (sources.py). The full run first
writes them to a catalog: one Parquet file of rows with the stage-table
columns (`lance_io.SCHEMA`, no image bytes) plus `image_key` and
`image_shard`, which say where fetch.py stored the image. Ingest joins the
two. Building the catalog needs no images, so its counts are known before
any download.

Stage 1 rows, one per image, in this order (dedup keeps the first copy):

1. coco_train2017: license ids in `coco.allowed_license_ids`. `captions` holds
   the COCO captions, then the COCO Localized Narratives for that image.
2. textcaps: one caption per Open Images image (the first in the file).
3. open_images: Localized Narratives on Open Images train, one narrative per
   image, a seeded sample of `open_images.count` images. Images that TextCaps
   also uses are left out, so no image appears twice.

Stage 2 rows:

1. coco_train2017: the same images. `text` is the first COCO caption, asked
   for with a caption prompt, and `qa` holds the VQAv2 train questions on the
   image with their `multiple_choice_answer`.
2. open_images: a seeded subset of the stage-1 Open Images rows, caption only.
3. Cauldron QA subsets, built by `cauldron_rows` from the parquet files.

Open Images rows keep Author, License and OriginalLandingURL for attribution
(columns `author`, `license_url`, `url`).
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from pipeline import coco
from pipeline.lance_io import SCHEMA

CATALOG_SCHEMA = pa.schema(
    list(SCHEMA) + [pa.field("image_key", pa.string()), pa.field("image_shard", pa.string())]
)

OPEN_IMAGES_LICENSE = "CC BY 2.0"
OPEN_IMAGES_BUCKET = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"


def flickr_id(url: str | None) -> str | None:
    """Photo id from a Flickr static URL (`.../5898076654_51085e157c_o.jpg`) or photo page."""
    if not url:
        return None
    last = url.rstrip("/").split("/")[-1]
    match = re.match(r"(\d+)", last)
    return match.group(1) if match else None


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


# ---------------------------------------------------------------------------
# COCO
# ---------------------------------------------------------------------------


def coco_rows(cfg: dict, split: str) -> list[dict]:
    """License-filtered COCO train rows, or every val2017 image (eval only)."""
    ccfg = cfg["coco"]
    annotations = coco.load_annotations(ccfg[f"{split}_captions"])
    if split == "train":
        images = coco.permissive_images(annotations, frozenset(ccfg["allowed_license_ids"]))
    else:
        images = sorted(annotations["images"], key=lambda im: im["id"])
    captions = coco.captions_by_image(annotations)
    narratives = coco_narratives(cfg) if split == "train" else {}
    urls = coco.license_urls(annotations)
    rows = []
    for im in images:
        key = f"coco_{split}2017/{im['id']:012d}"
        texts = captions.get(im["id"], [])
        rows.append(
            {
                "id": key,
                "source": f"coco_{split}2017",
                "source_id": im["id"],
                "text": texts[0] if texts else None,
                "captions": texts + narratives.get(im["id"], []),
                "qa": "[]",
                "license": coco.LICENSE_SHORT_NAMES[im["license"]],
                "license_url": urls[im["license"]],
                "url": im["coco_url"],
                "author": None,  # COCO does not list authors
                "flickr_id": flickr_id(im.get("flickr_url")),
                "image_key": key,
                "fetch_url": im["coco_url"],
            }
        )
    return rows


def coco_narratives(cfg: dict) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for r in read_jsonl(cfg["catalog"]["ln_coco_train"]):
        out.setdefault(int(r["image_id"]), []).append(r["caption"].strip())
    return out


# ---------------------------------------------------------------------------
# Open Images: TextCaps and Localized Narratives
# ---------------------------------------------------------------------------


def open_images_info(path: str) -> dict[str, dict]:
    """ImageID -> attribution columns from the Open Images image list."""
    columns = ["ImageID", "OriginalURL", "OriginalLandingURL", "License", "Author"]
    table = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(include_columns=columns))
    return {r["ImageID"]: r for r in table.to_pylist()}


def open_images_row(source: str, image_id: str, caption: str, info: dict) -> dict:
    key = f"open_images/{image_id}"
    return {
        "id": f"{source}/{image_id}",
        "source": source,
        "source_id": None,  # Open Images ids are hex strings; the id column holds it
        "text": caption,
        "captions": [caption],
        "qa": "[]",
        "license": OPEN_IMAGES_LICENSE,
        "license_url": info["License"],
        "url": info["OriginalLandingURL"],
        "author": info["Author"],
        "flickr_id": flickr_id(info["OriginalURL"]),
        "image_key": key,
        "fetch_url": OPEN_IMAGES_BUCKET.format(image_id),
    }


def textcaps_rows(cfg: dict, info: dict[str, dict]) -> list[dict]:
    with open(cfg["catalog"]["textcaps_train"]) as f:
        data = json.load(f)["data"]
    first: dict[str, str] = {}
    for entry in data:
        first.setdefault(entry["image_id"], entry["caption_str"].strip())
    return [open_images_row("textcaps", i, c, info[i]) for i, c in sorted(first.items())]


def open_images_rows(cfg: dict, info: dict[str, dict], exclude: set[str]) -> list[dict]:
    """One narrative per image (the first in the file), seeded sample of `count` images."""
    first: dict[str, str] = {}
    for r in read_jsonl(cfg["catalog"]["ln_open_images_train"]):
        if r["image_id"] not in exclude:
            first.setdefault(r["image_id"], r["caption"].strip())
    ids = sorted(i for i in first if i in info)
    picked = sorted(
        random.Random(cfg["seed"]).sample(ids, min(cfg["catalog"]["open_images_count"], len(ids)))
    )
    return [open_images_row("open_images", i, first[i], info[i]) for i in picked]


# ---------------------------------------------------------------------------
# VQAv2
# ---------------------------------------------------------------------------


def vqav2_pairs(questions_path: str, annotations_path: str) -> dict[int, list[list[str]]]:
    """image_id -> [[question, multiple_choice_answer], ...] in question_id order."""
    with open(questions_path) as f:
        questions = json.load(f)["questions"]
    with open(annotations_path) as f:
        answers = {
            a["question_id"]: a["multiple_choice_answer"] for a in json.load(f)["annotations"]
        }
    out: dict[int, list[list[str]]] = {}
    for q in sorted(questions, key=lambda q: q["question_id"]):
        out.setdefault(q["image_id"], []).append([q["question"], answers[q["question_id"]]])
    return out


# ---------------------------------------------------------------------------
# Catalogs
# ---------------------------------------------------------------------------


def stage1_rows(cfg: dict, info: dict[str, dict]) -> list[dict]:
    textcaps = textcaps_rows(cfg, info)
    exclude = {r["id"].split("/")[1] for r in textcaps}
    return coco_rows(cfg, "train") + textcaps + open_images_rows(cfg, info, exclude)


def stage2_rows(cfg: dict, stage1: list[dict]) -> list[dict]:
    """COCO rows with VQAv2 turns, plus a subset of the Open Images caption rows."""
    ccfg = cfg["catalog"]
    vqa = vqav2_pairs(ccfg["vqav2_train_questions"], ccfg["vqav2_train_annotations"])
    max_turns = ccfg["max_qa_turns"]
    rows = []
    for row in stage1:
        if row["source"] == "coco_train2017":
            pairs = vqa.get(row["source_id"], [])[:max_turns]
            rows.append({**row, "qa": json.dumps(pairs)})
    open_images = [r for r in stage1 if r["source"] == "open_images"]
    picked = random.Random(cfg["seed"]).sample(
        open_images, min(ccfg["stage2_open_images"], len(open_images))
    )
    picked_ids = {r["id"] for r in picked}
    rows += [r for r in open_images if r["id"] in picked_ids]
    return rows


def fetch_items(rows: list[dict]) -> list[dict]:
    """Distinct {key, url} pairs to download."""
    items = {r["image_key"]: r["fetch_url"] for r in rows}
    return [{"key": k, "url": u} for k, u in items.items()]


def attach_shards(rows: list[dict], shards: list[dict]) -> None:
    where = {item["key"]: s["path"] for s in shards for item in s["items"]}
    for row in rows:
        row["image_shard"] = where[row["image_key"]]


def write_catalog(rows: list[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        [{f.name: r.get(f.name) for f in CATALOG_SCHEMA} for r in rows], schema=CATALOG_SCHEMA
    )
    pq.write_table(table, path)


def read_catalogs(paths: list[str]) -> list[dict]:
    rows = []
    for path in paths:
        rows += pq.read_table(path).to_pylist()
    return rows


def counts(rows: list[dict]) -> dict:
    return {
        "rows": len(rows),
        "rows_by_source": dict(Counter(r["source"] for r in rows)),
        "captions_by_source": dict(
            Counter(r["source"] for r in rows for _ in (r["captions"] or []))
        ),
        "qa_turns_by_source": dict(
            Counter(r["source"] for r in rows for _ in json.loads(r["qa"] or "[]"))
        ),
    }
