"""Broadened stage-2 rows from parquet sources with embedded images.

Like cauldron.py: read a source's parquet files, sample rows, normalize each
image (fetch.shard_record), write image shards and a catalog file. Each
source has a `kind`, which says how a parquet row becomes turns:

| kind          | sources                      | turns                                              |
| ------------- | ---------------------------- | -------------------------------------------------- |
| qa            | Cauldron / FineVision QA     | the row's (user, assistant) pairs                  |
| synthchartnet | SynthChartNet                | chart type, largest / smallest category, count,    |
|               |                              | from the chart's table (programmatic)              |
| synthcodenet  | SynthCodeNet                 | transcribe the code                                |
| doclaynet     | DocLayNet v1.1               | page type, table / picture counts, title region    |
| pubtabnet     | PubTabNet (HTML)             | number of rows and columns                         |

Every turn then goes through its legibility rule (legibility.py, named per
source in the config). Rows with no legible turn are not trained on; they and
the deferred turns of kept rows go to `catalog.dir/deferred/<source>.parquet`
for v0.2 (image tiling). Counts of both are in the returned stats.

Catalogs and shards go to `catalog.build_dir` and `catalog.build_shards_dir`,
apart from the stage-1 and first stage-2 files: some sources here share a
name with the first stage-2 build (`cauldron_plotqa`), whose files must stay
as they were so that build can be reproduced.
"""

import ast
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from pipeline import legibility
from pipeline.catalog import write_catalog
from pipeline.fetch import shard_record, write_shard

COLUMNS = {
    "qa": ["images", "texts"],
    "synthchartnet": ["images", "texts"],
    "synthcodenet": ["images", "texts"],
    "doclaynet": ["image", "category_id", "bboxes", "metadata"],
    "pubtabnet": ["image", "html"],
}

DOCLAYNET_CLASSES = {
    1: "caption", 2: "footnote", 3: "formula", 4: "list item", 5: "page footer",
    6: "page header", 7: "picture", 8: "section header", 9: "table", 10: "text", 11: "title",
}  # fmt: skip


def image_bytes(raw: dict, kind: str) -> bytes | None:
    if kind in ("doclaynet", "pubtabnet"):
        return (raw["image"] or {}).get("bytes")
    images = raw["images"] or []
    if len(images) != 1 or not images[0]:
        return None
    return images[0].get("bytes")


# ---------------------------------------------------------------------------
# Turns per kind. Each returns (turns, deferred turns) before or after the
# legibility rule, as noted.
# ---------------------------------------------------------------------------


def qa_turns(raw: dict, group: str) -> list[list[str]]:
    return [[t["user"], t["assistant"], group] for t in raw["texts"]]


def number(cell: str) -> float | None:
    try:
        return float(cell.replace(",", "").replace("%", "").strip())
    except ValueError:
        return None


def synthchartnet_turns(raw: dict, group: str) -> tuple[list, list]:
    """Legible turns derived from the chart's table; the full transcription is deferred."""
    otsl = raw["texts"][0]["assistant"]
    deferred = [[raw["texts"][0]["user"], otsl, group]]
    kind = re.search(r"<(\w+?)_chart>", otsl)
    turns = []
    if kind:
        turns.append(
            ["What type of chart is this?", f"A {kind.group(1).replace('_', ' ')} chart.", group]
        )
    body = re.sub(r"<loc_\d+>|<chart>|</chart>|<\w+_chart>", "", otsl)
    rows = [r for r in body.split("<nl>") if r.strip()]
    cells = [[c.strip() for c in re.split(r"<[a-z]cel>", r) if c.strip()] for r in rows]
    # One category row and one value row: a single series, so largest and smallest are defined.
    if len(cells) == 2 and len(cells[0]) == len(cells[1]) >= 2:
        labels, values = cells[0], [number(v) for v in cells[1]]
        if all(v is not None for v in values) and len(set(values)) == len(values):
            hi, lo = labels[values.index(max(values))], labels[values.index(min(values))]
            turns.append(["Which category has the largest value?", hi, group])
            turns.append(["Which category has the smallest value?", lo, group])
        turns.append(["How many categories does the chart show?", str(len(labels)), group])
    return turns, deferred


def synthcodenet_turns(raw: dict, group: str, lcfg: dict) -> tuple[list, list]:
    text = raw["texts"][0]["assistant"]
    code = re.sub(r"^<code>(<loc_\d+>)*(<_[^>]+_>)?", "", text).removesuffix("</code>")
    turn = ["Transcribe the code in this image.", code, group]
    return ([turn], []) if legibility.code_is_legible(code, lcfg) else ([], [turn])


def region(y_center: float, height: float) -> str:
    third = y_center / height
    return "at the top" if third < 1 / 3 else "in the middle" if third < 2 / 3 else "at the bottom"


def doclaynet_turns(raw: dict, group: str, lcfg: dict) -> tuple[list, list]:
    """Page type, counts and title position: layout, legible at 224 px."""
    meta, classes = raw["metadata"], [DOCLAYNET_CLASSES[c] for c in raw["category_id"]]
    page_type = meta["doc_category"].replace("_", " ")
    turns = [["What kind of document page is this?", f"A page from {page_type}.", group]]
    counts = Counter(classes)
    for name in ("table", "picture"):
        if counts[name] <= lcfg["max_count"]:
            turns.append([f"How many {name}s are on this page?", str(counts[name]), group])
    titles = [
        b for b, c in zip(raw["bboxes"], classes, strict=True) if c in ("title", "section header")
    ]
    if len(titles) == 1:
        _x, y, _w, h = titles[0]
        turns.append(
            [
                "Where is the heading on this page?",
                f"It is {region(y + h / 2, meta['coco_height'])}.",
                group,
            ]
        )
    return turns, []


def pubtabnet_turns(raw: dict, group: str, lcfg: dict) -> tuple[list, list]:
    """Row and column counts, kept if a row is at least `min_row_px` tall at 224 px."""
    html = ast.literal_eval(raw["html"])
    tokens = html["structure"]["tokens"]
    n_rows = tokens.count("<tr>")
    first_row = tokens[: tokens.index("</tr>")] if "</tr>" in tokens else tokens
    n_cols = 0
    for i, tok in enumerate(first_row):
        if tok == "<td>":
            n_cols += 1
        elif tok == "<td":
            span = re.search(r'colspan="(\d+)"', "".join(first_row[i : i + 3]))
            n_cols += int(span.group(1)) if span else 1
    turns = [
        ["How many rows does this table have?", str(n_rows), group],
        ["How many columns does this table have?", str(n_cols), group],
    ]
    legible = (
        n_rows and lcfg["side"] / n_rows >= lcfg["min_row_px"] and n_cols <= lcfg["max_columns"]
    )
    return (turns, []) if legible else ([], turns)


def turns_for(raw: dict, subset: dict, lcfg: dict) -> tuple[list, list]:
    kind, group = subset["kind"], subset["name"]
    if kind == "qa":
        rule = getattr(legibility, subset["legibility"])
        return rule(qa_turns(raw, group), lcfg)
    if kind == "synthchartnet":
        return synthchartnet_turns(raw, group)
    if kind == "synthcodenet":
        return synthcodenet_turns(raw, group, lcfg)
    if kind == "doclaynet":
        return doclaynet_turns(raw, group, lcfg)
    if kind == "pubtabnet":
        return pubtabnet_turns(raw, group, lcfg)
    raise ValueError(f"unknown kind {kind}")


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def iter_rows(paths: list[str], columns: list[str]):
    index = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=columns):
            for row in batch.to_pylist():
                yield index, row
                index += 1


def total_rows(paths: list[str]) -> int:
    return sum(pq.ParquetFile(p).metadata.num_rows for p in paths)


def base_row(key: str, subset: dict, index: int, cfg: dict) -> dict:
    return {
        "id": key,
        "source": subset["name"],
        "source_id": index,
        "text": None,
        "captions": [],
        "license": subset["license"],
        "license_url": None,
        "url": f"hf://datasets/{subset['repo']}@{subset['revision']}",
        "image_key": key,
    }


def build(subset: dict, paths: list[str], cfg: dict) -> dict:
    """Sample `subset['rows']` rows (all when null) of one source; write shards and catalogs."""
    start = time.time()
    ccfg, lcfg = cfg["catalog"], cfg["legibility"]
    out_dir, shards_dir = ccfg["build_dir"], ccfg["build_shards_dir"]
    name, kind = subset["name"], subset["kind"]
    n_total = total_rows(paths)
    wanted = subset.get("rows")
    picked = set(range(n_total))
    if wanted is not None and wanted < n_total:
        picked = set(random.Random(cfg["seed"]).sample(range(n_total), wanted))

    rows, deferred_rows, records, shard_paths = [], [], [], []
    counts = Counter()

    def flush():
        path = f"{shards_dir}/{name}/{len(shard_paths):05d}.parquet"
        write_shard(records, Path(path))
        for row in rows[len(rows) - len(records) :]:  # the rows of these records
            row["image_shard"] = path
        shard_paths.append(path)
        records.clear()

    for index, raw in iter_rows(paths, COLUMNS[kind]):
        if index not in picked:
            continue
        data = image_bytes(raw, kind)
        if data is None:
            counts["skipped_not_one_image"] += 1
            continue
        kept, deferred = turns_for(raw, subset, lcfg)
        kept = kept[: ccfg["max_qa_turns"]]
        counts["turns_kept"] += len(kept)
        counts["turns_deferred"] += len(deferred)
        key = f"{name}/{index:07d}"
        if deferred:
            deferred_rows.append(base_row(key, subset, index, cfg) | {"qa": json.dumps(deferred)})
        if not kept:
            counts["rows_deferred"] += 1
            continue
        counts["rows_kept"] += 1
        records.append(shard_record(key, data, ccfg["max_side"], ccfg["jpeg_quality"]))
        rows.append(base_row(key, subset, index, cfg) | {"qa": json.dumps(kept)})
        if len(records) == ccfg["shard_size"]:
            flush()
    if records:
        flush()
    write_catalog(rows, f"{out_dir}/{name}.parquet")
    write_catalog(deferred_rows, f"{out_dir}/deferred/{name}.parquet")
    return {
        "source": name,
        "kind": kind,
        "legibility": subset.get("legibility", kind),
        "rows_in_source": n_total,
        "rows_sampled": len(picked),
        **dict(counts),
        "shards": len(shard_paths),
        "seconds": round(time.time() - start, 1),
    }


def merge_same_images(primary: list[dict], secondary: list[dict]) -> tuple[list, list, int]:
    """Append the turns of `secondary` rows to the `primary` row with the same image.

    CLEVR-Math renders its questions on CLEVR images, so most CLEVR-Math rows
    carry the same image bytes as a CLEVR row (maintainer decision Nov 27: merge,
    do not drop). Images are matched by sha256 of the normalized bytes, read
    from the shards. Turns keep their own group, so pack makes separate
    conversations of them. Returns (primary rows, unmatched secondary rows,
    rows merged).
    """
    from pipeline.fetch import read_shard

    def sha_of(rows):
        out = {}
        for shard in sorted({r["image_shard"] for r in rows}):
            out |= {rec["key"]: rec["sha256"] for rec in read_shard(shard, with_bytes=False)}
        return out

    primary_sha, secondary_sha = sha_of(primary), sha_of(secondary)
    by_sha = {primary_sha[r["image_key"]]: r for r in primary}
    unmatched, merged = [], 0
    for row in secondary:
        target = by_sha.get(secondary_sha[row["image_key"]])
        if target is None:
            unmatched.append(row)
            continue
        target["qa"] = json.dumps(json.loads(target["qa"]) + json.loads(row["qa"]))
        merged += 1
    return primary, unmatched, merged
