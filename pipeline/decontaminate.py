"""Stage 4: decontaminate.

Reads `deduped`, writes `decontaminated`. First builds an eval manifest:

- images: Track A eval scenes and a sample of COCO val2017, by sha256 and pHash
- captions: every COCO val2017 caption, as word n-grams (n = `ngram`, 13)

Then checks each training row against the manifest:

1. eval_sha256     - identical bytes to an eval image. Drops the row.
                     Stage 3 stores images larger than eval images (672 vs
                     512 px), so their sha256 can never equal an eval
                     image's. Its builder also normalizes each original
                     file the way eval images were and saves that sha256
                     and pHash (`eval_side_hashes`); both are checked too.
1b. eval_scene_params - Track A only: the same scene parameters (objects,
                     cells, letter; `scenes.layout_key`) as an eval scene.
                     Drops the row. Rendering is deterministic, so today
                     this finds nothing that sha256 has not already found.
                     It still holds if rendering or encoding changes
                     (a new font, JPEG), which would change every hash.
2. eval_phash      - pHash within `phash_max_distance` of an eval photo
                     (not applied to Track A, see dedup.py). Drops the row.
3. caption n-gram  - a caption shares a word n-gram with an eval caption.
                     Drops that caption only: the image is not an eval image,
                     and its other captions are still clean training text.
                     The row is dropped (reason `eval_caption_ngram`) only
                     when no caption is left.

Why 13 and not 8: 8-grams fire on stock phrasing ("a man riding a wave on top
of"), which removed 408 of 2,500 rows on the sample. 13-grams follow the
GPT-3 decontamination setup and only fire on real copies.

Most COCO captions are shorter than 13 words (86% of val2017), so they have
no 13-gram at all. A short eval caption therefore matches only a training
caption that is identical to it after lowercasing and stripping punctuation.

Track A questions are templated, so n-gram overlap says nothing about them;
Track A eval scenes are matched by sha256 and scene parameters instead.
Small scenes have few layouts (one shape and no letter: 162). Dedup keeps
one copy of each, and this stage then drops the ones eval also has: 199 of
43,768 deduped training scenes on the 50k config, nearly all one-shape
scenes without a letter.

As a sanity check it also counts COCO image ids present in both train and
val. COCO splits are disjoint by id, so this should be 0.

    uv run python -m pipeline.decontaminate --config configs/pipeline.yaml
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import coco, evalsets, sources
from pipeline.common import STAGE_TAGS, image_facts, load_config, removal, write_stats
from pipeline.lance_io import ImageStore, read_rows, write_plain_table, write_rows
from track_a.scenes import layout_key

STAGE = "decontaminate"
INPUT_TAG = STAGE_TAGS["dedup"]


# ---------------------------------------------------------------------------
# Eval manifest
# ---------------------------------------------------------------------------


def words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", text.lower()))


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    w = words(text)
    return {w[i : i + n] for i in range(len(w) - n + 1)}


def eval_rows_and_texts(cfg: dict) -> tuple[list[dict], list[str], list[str]]:
    """Eval images (with hashes), eval captions, and other eval texts (questions)."""
    dc = cfg[STAGE]
    if dc.get("eval_images_uri"):
        texts = evalsets.load_table(dc["eval_texts_uri"])
        captions = [t["text"] for t in texts if t["kind"] == "caption"]
        questions = [t["text"] for t in texts if t["kind"] == "question"]
        return evalsets.load_table(dc["eval_images_uri"]), captions, questions
    eval_rows = sources.eval_image_rows(cfg)
    for row in eval_rows:
        row.update(image_facts(row["image"]))
    return eval_rows, sources.eval_captions(cfg), []


def build_manifest(cfg: dict) -> dict:
    eval_rows, captions, questions = eval_rows_and_texts(cfg)
    n = cfg[STAGE]["ngram"]
    skip = set(cfg[STAGE]["phash_skip_sources"])
    by_sha = {r["sha256"]: r["id"] for r in eval_rows}
    by_sha |= {r["orig_sha256"]: r["id"] for r in eval_rows if r.get("orig_sha256")}
    with_phash = [r for r in eval_rows if r["source"] not in skip and r["phash"] is not None]
    texts = captions + questions
    return {
        "rows": eval_rows,
        "sha256": by_sha,
        "phash_ids": [r["id"] for r in with_phash],
        "phash": np.array([int(r["phash"], 16) for r in with_phash], dtype=np.uint64),
        "flickr_ids": {r["flickr_id"]: r["id"] for r in eval_rows if r.get("flickr_id")},
        "scene_keys": {
            layout_key(r["source_id"]): r["id"] for r in eval_rows if r["source"] == "track_a"
        },
        "ngrams": set().union(*(ngrams(t, n) for t in texts)) if texts else set(),
        "short_captions": {words(c) for c in captions if len(words(c)) < n},
        "n_captions": len(captions),
        "n_questions": len(questions),
    }


def save_manifest(manifest: dict, uri: str) -> int:
    """Store the image half of the manifest (hashes only, no bytes) as a Lance table."""
    rows = manifest["rows"]
    table = pa.table(
        {
            "id": [r["id"] for r in rows],
            "source": [r["source"] for r in rows],
            "source_id": pa.array([r["source_id"] for r in rows], type=pa.int64()),
            "sha256": [r["sha256"] for r in rows],
            "phash": [r["phash"] for r in rows],
            "captions": pa.array([r["captions"] for r in rows], type=pa.list_(pa.string())),
        }
    )
    return write_plain_table(table, uri).version


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def add_eval_side_facts(rows: list[dict], cfg: dict) -> int:
    """With `decontaminate.eval_side_hashes` set (stage 3): add `eval_side_sha256`
    and `eval_side_phash` to each row, in memory only. Returns rows matched.

    The hashes were computed by stage3_builders.py from the original file,
    normalized exactly as eval images were (512 px, JPEG 90). Re-normalizing
    the stored 672 px JPEG would not give the same bytes, so they cannot be
    computed here. Files are keyed by row id.
    """
    directory = cfg[STAGE].get("eval_side_hashes")
    if not directory:
        return 0
    facts = {}
    for path in sorted(Path(directory).glob("*.parquet")):
        for rec in pq.read_table(path).to_pylist():
            facts[rec["key"]] = (rec["eval_side_sha256"], rec["eval_side_phash"])
    matched = 0
    for row in rows:
        if row["id"] in facts:
            row["eval_side_sha256"], row["eval_side_phash"] = facts[row["id"]]
            matched += 1
    return matched


def image_match(row: dict, manifest: dict, cfg: dict) -> tuple[str, str] | None:
    """Return (reason, eval id) if the row's image is an eval image."""
    for key in (row["sha256"], row.get("orig_sha256"), row.get("eval_side_sha256")):
        if key in manifest["sha256"]:
            return "eval_sha256", manifest["sha256"][key]
    if row.get("flickr_id") in manifest.get("flickr_ids", {}):
        return "eval_flickr_id", manifest["flickr_ids"][row["flickr_id"]]
    if row["source"] == "track_a" and row["source_id"] is not None:
        key = layout_key(row["source_id"])
        if key in manifest["scene_keys"]:
            return "eval_scene_params", manifest["scene_keys"][key]

    dc = cfg[STAGE]
    if row["source"] not in set(dc["phash_skip_sources"]) and manifest["phash"].size:
        for phash in (row["phash"], row.get("eval_side_phash")):
            if phash is None:
                continue
            distances = np.bitwise_count(manifest["phash"] ^ np.uint64(int(phash, 16)))
            if distances.min() <= dc["phash_max_distance"]:
                return "eval_phash", manifest["phash_ids"][int(distances.argmin())]
    return None


def caption_match(caption: str, manifest: dict, n: int) -> str | None:
    """Return the shared n-gram (or the whole short caption) if the caption is eval text."""
    if words(caption) in manifest["short_captions"]:
        return " ".join(words(caption))
    shared = ngrams(caption, n) & manifest["ngrams"]
    return " ".join(next(iter(shared))) if shared else None


def clean_row(row: dict, manifest: dict, cfg: dict) -> tuple[dict | None, dict | None, int]:
    """Decontaminate one row. Returns (kept row or None, removal or None, captions dropped).

    Also used by stage 6 (select) to build the v_raw variant.
    """
    hit = image_match(row, manifest, cfg)
    if hit:
        return None, removal(row, hit[0], match=hit[1]), 0

    n = cfg[STAGE]["ngram"]
    captions = row["captions"] or []
    hits = [caption_match(c, manifest, n) for c in captions]
    clean = [c for c, h in zip(captions, hits, strict=True) if h is None]
    dropped = len(captions) - len(clean)
    if dropped == 0:
        return row, None, 0
    if not clean:
        first_hit = next(h for h in hits if h)
        return None, removal(row, "eval_caption_ngram", match=first_hit), dropped
    row = {**row, "captions": clean}
    if row["text"] not in clean:
        row["text"] = clean[0]  # `text` was an eval caption; use the first clean one
    return row, None, dropped


def clean_qa(row: dict, manifest: dict, cfg: dict) -> tuple[dict, int, str | None]:
    """Drop QA turns whose question shares an n-gram with eval text.

    Returns (row, turns dropped, first shared n-gram or None).
    """
    dc = cfg[STAGE]
    turns = json.loads(row.get("qa") or "[]")
    if not turns or row["source"] in set(dc.get("qa_skip_sources", [])):
        return row, 0, None
    n = dc["ngram"]
    hits = [ngrams(turn[0], n) & manifest["ngrams"] for turn in turns]  # turn[0]: the question
    clean = [t for t, h in zip(turns, hits, strict=True) if not h]
    if len(clean) == len(turns):
        return row, 0, None
    first_hit = " ".join(next(iter(next(h for h in hits if h))))
    return {**row, "qa": json.dumps(clean)}, len(turns) - len(clean), first_hit


def clean_rows(rows: list[dict], manifest: dict, cfg: dict) -> tuple[list[dict], list[dict], dict]:
    kept, removed = [], []
    counts = {
        "captions_dropped": 0,
        "rows_with_captions_dropped": 0,
        "qa_turns_dropped": 0,
        "rows_with_qa_turns_dropped": 0,
    }
    for row in rows:
        out, gone, dropped = clean_row(row, manifest, cfg)
        counts["captions_dropped"] += dropped
        counts["rows_with_captions_dropped"] += int(dropped > 0 and out is not None)
        if out is not None:
            out, qa_dropped, hit = clean_qa(out, manifest, cfg)
            counts["qa_turns_dropped"] += qa_dropped
            if not out.get("captions") and out.get("qa") in (None, "[]"):
                gone, out = removal(row, "eval_question_ngram", match=hit), None
            else:
                counts["rows_with_qa_turns_dropped"] += int(qa_dropped > 0)
        if out is None:
            removed.append(gone)
        else:
            kept.append(out)
    return kept, removed, counts


def removed_by_eval_set(removed: list[dict], manifest: dict) -> dict:
    """Counts of image matches per (reason, eval set). Text matches have no eval set."""
    eval_set = {r["id"]: r.get("eval_set", r["source"]) for r in manifest["rows"]}
    out: dict[str, int] = {}
    for r in removed:
        key = f"{r['reason']}/{eval_set.get(r['match'], 'text')}"
        out[key] = out.get(key, 0) + 1
    return out


def coco_id_overlap(rows: list[dict], cfg: dict) -> int:
    train_ids = {r["source_id"] for r in rows if r["source"] == "coco_train2017"}
    if not train_ids:
        return 0  # nothing to compare (Track A-only config, no COCO files)
    val_ids = {im["id"] for im in coco.load_annotations(cfg["coco"]["val_captions"])["images"]}
    return len(train_ids & val_ids)


def run(cfg: dict) -> dict:
    start = time.time()
    rows, in_version = read_rows(cfg["dataset_uri"], INPUT_TAG)
    rows_with_eval_side = add_eval_side_facts(rows, cfg)
    manifest = build_manifest(cfg)
    manifest_version = save_manifest(manifest, cfg["eval_manifest_uri"])

    kept, removed, caption_counts = clean_rows(rows, manifest, cfg)

    ds = write_rows(kept, cfg["dataset_uri"], STAGE_TAGS[STAGE])
    stats = {
        "input_version": in_version,
        "input_tag": INPUT_TAG,
        "output_version": ds.version,
        "output_tag": STAGE_TAGS[STAGE],
        "rows_in": len(rows),
        "rows_out": len(kept),
        # Row drops: image hash matches, plus rows with every caption matched.
        "rows_removed_image_hash": sum(
            r["reason"] in ("eval_sha256", "eval_scene_params", "eval_flickr_id", "eval_phash")
            for r in removed
        ),
        "rows_removed_all_questions_matched": sum(
            r["reason"] == "eval_question_ngram" for r in removed
        ),
        "removed_by_reason_and_eval_set": removed_by_eval_set(removed, manifest),
        "rows_removed_all_captions_matched": sum(
            r["reason"] == "eval_caption_ngram" for r in removed
        ),
        # Caption drops on rows that were kept.
        **caption_counts,
        "eval_manifest": {
            "uri": cfg["eval_manifest_uri"],
            "version": manifest_version,
            "images": len(manifest["rows"]),
            "track_a_scene_keys": len(manifest["scene_keys"]),
            "images_with_phash_check": int(manifest["phash"].size),
            "captions": manifest["n_captions"],
            "questions": manifest.get("n_questions", 0),
            "caption_ngrams": len(manifest["ngrams"]),
            "short_captions_exact": len(manifest["short_captions"]),
        },
        "rows_with_eval_side_hashes": rows_with_eval_side,
        "coco_train_val_id_overlap": coco_id_overlap(rows, cfg),
        "seconds": round(time.time() - start, 2),
    }
    return write_stats(cfg, STAGE, stats, removed, ImageStore(cfg["images_uri"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: remove eval images and captions.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    stats = run(load_config(parser.parse_args().config))
    print(
        f"decontaminate: {stats['rows_in']} -> {stats['rows_out']} rows "
        f"{stats['removed_by_reason']}, captions dropped={stats['captions_dropped']} "
        f"on {stats['rows_with_captions_dropped']} kept rows, "
        f"id overlap={stats['coco_train_val_id_overlap']}"
    )


if __name__ == "__main__":
    main()
