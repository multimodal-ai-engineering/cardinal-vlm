"""Eval manifests for decontamination (rule 4), built before any training data is cleaned.

Every eval image is hashed (sha256 and pHash) after the same normalization
as training images (fetch.shard_record), so an exact copy still matches by
sha256 after resizing. The sha256 of the original file is kept too.

| eval set      | images                          | texts                                  |
| ------------- | ------------------------------- | -------------------------------------- |
| coco_val2017  | all 5,000 val2017 images        | every caption                          |
| vqav2_eval    | the same val2017 images         | questions on val2017 images            |
| vqav2_val     | (none: val2014 images, below)   | every VQAv2 val question               |
| cv_bench      | all 2,638 rows (2D and 3D)      | prompts                                |
| mmbench_dev   | all 4,329 English dev rows      | question, hint and options             |
| textvqa_val   | all 3,166 val images            | the 5,000 questions                    |
| chartqa_test  | all 2,500 rows                  | queries                                |

TextVQA val images are Open Images train images, so they carry a Flickr
photo id; decontaminate drops any training photo with the same id (964 of
them are in the Open Images narratives pool, 364 in our stage-1 sample, and
3 are COCO train2017 photos).
TextVQA val was added on Nov 26 with ChartQA test.

VQAv2 val uses COCO val2014 images, and most val2014 images are in COCO
train2017, which stage 1 trains on. So the VQAv2 eval subset uses only
questions whose image is in val2017, which no training row uses. All VQAv2
val questions are still decontaminated against stage-2 text (13-grams).

Outputs on the Volume:
- `eval_images_uri`: one row per eval image: hashes, Flickr id, captions.
- `eval_texts_uri`: one row per eval text.
- `eval_dir/<set>.jsonl`: the questions and answers of each set, for eval.
"""

import base64
import json
import time
from collections import Counter
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import catalog
from pipeline.fetch import read_shard, shard_record
from pipeline.lance_io import write_plain_table

EVAL_IMAGES_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("eval_set", pa.string()),
        pa.field("source", pa.string()),
        pa.field("source_id", pa.int64()),
        pa.field("sha256", pa.string()),
        pa.field("orig_sha256", pa.string()),
        pa.field("phash", pa.string()),
        pa.field("flickr_id", pa.string()),
        pa.field("captions", pa.list_(pa.string())),
    ]
)

EVAL_TEXTS_SCHEMA = pa.schema(
    [
        pa.field("eval_set", pa.string()),
        pa.field("id", pa.string()),
        pa.field("kind", pa.string()),  # caption or question
        pa.field("text", pa.string()),
    ]
)


def image_bytes(value) -> bytes:
    """Image cell from a HF parquet file: {bytes, path} struct, raw bytes or base64 text."""
    if isinstance(value, dict):
        value = value["bytes"]
    if isinstance(value, str):
        return base64.b64decode(value)
    return value


def write_jsonl(rows: list[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


# ---------------------------------------------------------------------------
# One builder per eval set. Each returns (image rows, text rows, manifest rows).
# ---------------------------------------------------------------------------


def coco_val(cfg: dict, val_rows: list[dict]) -> tuple[list, list, list]:
    facts = {}
    for shard in sorted({r["image_shard"] for r in val_rows}):
        for rec in read_shard(shard, with_bytes=False):
            facts[rec["key"]] = rec
    images, texts = [], []
    for r in val_rows:
        f = facts.get(r["image_key"])
        if f is None:
            continue  # download failed; counted in the summary
        images.append(
            {
                "id": r["id"],
                "eval_set": "coco_val2017",
                "source": "coco_val2017",
                "source_id": r["source_id"],
                "sha256": f["sha256"],
                "orig_sha256": f["orig_sha256"],
                "phash": f["phash"],
                "flickr_id": r["flickr_id"],
                "captions": r["captions"],
            }
        )
        texts += [
            {"eval_set": "coco_val2017", "id": r["id"], "kind": "caption", "text": c}
            for c in r["captions"]
        ]
    manifest = [
        {"id": r["id"], "image_id": r["source_id"], "captions": r["captions"]} for r in val_rows
    ]
    return images, texts, manifest


def vqav2(cfg: dict, val2017_ids: set[int]) -> tuple[list, list, list]:
    ccfg = cfg["catalog"]
    with open(ccfg["vqav2_val_questions"]) as f:
        questions = json.load(f)["questions"]
    with open(ccfg["vqav2_val_annotations"]) as f:
        answers = {a["question_id"]: a for a in json.load(f)["annotations"]}
    texts, manifest = [], []
    for q in sorted(questions, key=lambda q: q["question_id"]):
        in_subset = q["image_id"] in val2017_ids
        eval_set = "vqav2_eval" if in_subset else "vqav2_val"
        texts.append(
            {
                "eval_set": eval_set,
                "id": str(q["question_id"]),
                "kind": "question",
                "text": q["question"],
            }
        )
        if in_subset:
            a = answers[q["question_id"]]
            manifest.append(
                {
                    "question_id": q["question_id"],
                    "image_id": q["image_id"],
                    "question": q["question"],
                    "answers": [x["answer"] for x in a["answers"]],
                    "multiple_choice_answer": a["multiple_choice_answer"],
                    "answer_type": a["answer_type"],
                }
            )
    return [], texts, manifest


def textvqa_val(cfg: dict, rows: list[dict]) -> tuple[list, list, list]:
    """`rows`: one catalog row per val image (catalog.open_images_row), fetched like training images."""
    with open(cfg["eval_sets"]["textvqa_val_json"]) as f:
        questions = json.load(f)["data"]
    facts = {}
    for shard in sorted({r["image_shard"] for r in rows}):
        for rec in read_shard(shard, with_bytes=False):
            facts[rec["key"]] = rec
    images = []
    for r in rows:
        f = facts.get(r["image_key"])
        if f is None:
            continue
        images.append(
            {"id": r["id"], "eval_set": "textvqa_val", "source": "textvqa_val", "source_id": None,
             "sha256": f["sha256"], "orig_sha256": f["orig_sha256"], "phash": f["phash"],
             "flickr_id": r["flickr_id"], "captions": []}
        )  # fmt: skip
    texts = [
        {
            "eval_set": "textvqa_val",
            "id": str(q["question_id"]),
            "kind": "question",
            "text": q["question"],
        }
        for q in questions
    ]
    manifest = [
        {k: q[k] for k in ("question_id", "image_id", "question", "answers")} for q in questions
    ]
    return images, texts, manifest


def chartqa(cfg: dict, paths: list[str]) -> tuple[list, list, list]:
    images, texts, manifest = [], [], []
    for i, r in enumerate(parquet_rows(paths, ["image", "query", "label", "human_or_machine"])):
        row_id = f"chartqa_test/{i}"
        images.append(hashed("chartqa_test", row_id, image_bytes(r["image"]), cfg))
        texts.append(
            {"eval_set": "chartqa_test", "id": row_id, "kind": "question", "text": r["query"]}
        )
        split = "human" if r["human_or_machine"] == 0 else "augmented"
        manifest.append({"id": row_id, "query": r["query"], "label": r["label"], "split": split,
                         "sha256": images[-1]["sha256"]})  # fmt: skip
    return images, texts, manifest


def parquet_rows(paths: list[str], columns: list[str]):
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            yield from batch.to_pylist()


def hashed(eval_set: str, row_id: str, data: bytes, cfg: dict) -> dict:
    ccfg = cfg["catalog"]
    rec = shard_record(row_id, data, ccfg["max_side"], ccfg["jpeg_quality"])
    return {
        "id": row_id,
        "eval_set": eval_set,
        "source": eval_set,
        "source_id": None,
        "sha256": rec["sha256"],
        "orig_sha256": rec["orig_sha256"],
        "phash": rec["phash"],
        "flickr_id": None,
        "captions": [],
    }


def cv_bench(cfg: dict, paths: list[str]) -> tuple[list, list, list]:
    cols = ["idx", "type", "task", "image", "prompt", "answer", "source_dataset", "source_filename"]
    images, texts, manifest = [], [], []
    for r in parquet_rows(paths, cols):
        row_id = f"cv_bench/{r['type']}/{r['idx']}"
        images.append(hashed("cv_bench", row_id, image_bytes(r["image"]), cfg))
        texts.append(
            {"eval_set": "cv_bench", "id": row_id, "kind": "question", "text": r["prompt"]}
        )
        manifest.append(
            {k: r[k] for k in cols if k != "image"} | {"id": row_id, "sha256": images[-1]["sha256"]}
        )
    return images, texts, manifest


def mmbench(cfg: dict, paths: list[str]) -> tuple[list, list, list]:
    cols = [
        "index",
        "question",
        "hint",
        "A",
        "B",
        "C",
        "D",
        "answer",
        "category",
        "source",
        "image",
    ]
    images, texts, manifest = [], [], []
    for r in parquet_rows(paths, cols):
        row_id = f"mmbench_dev/{r['index']}"
        images.append(hashed("mmbench_dev", row_id, image_bytes(r["image"]), cfg))
        options = [r[k] for k in "ABCD" if r[k] not in (None, "nan")]
        hint = r["hint"] if r["hint"] not in (None, "nan") else ""
        text = " ".join([hint, r["question"], *options]).strip()
        texts.append({"eval_set": "mmbench_dev", "id": row_id, "kind": "question", "text": text})
        manifest.append(
            {k: r[k] for k in cols if k != "image"} | {"id": row_id, "sha256": images[-1]["sha256"]}
        )
    return images, texts, manifest


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build(cfg: dict, val_rows: list[dict], textvqa_rows: list[dict] | None = None) -> dict:
    """Build every eval manifest. `val_rows` are the COCO val2017 catalog rows,
    `textvqa_rows` the TextVQA val image rows (both from the fetch plan)."""
    start = time.time()
    ecfg = cfg["eval_sets"]
    val2017_ids = {r["source_id"] for r in val_rows}
    parts = {
        "coco_val2017": coco_val(cfg, val_rows),
        "vqav2": vqav2(cfg, val2017_ids),
        "cv_bench": cv_bench(cfg, ecfg["cv_bench_parquet"]),
        "mmbench_dev": mmbench(cfg, ecfg["mmbench_parquet"]),
    }
    if textvqa_rows is not None:
        parts["textvqa_val"] = textvqa_val(cfg, textvqa_rows)
    if ecfg.get("chartqa_parquet"):
        parts["chartqa_test"] = chartqa(cfg, ecfg["chartqa_parquet"])
    images = [im for part in parts.values() for im in part[0]]
    texts = [t for part in parts.values() for t in part[1]]
    for name, part in parts.items():
        write_jsonl(part[2], f"{ecfg['dir']}/{name}.jsonl")
    write_plain_table(pa.Table.from_pylist(images, schema=EVAL_IMAGES_SCHEMA), ecfg["images_uri"])
    write_plain_table(pa.Table.from_pylist(texts, schema=EVAL_TEXTS_SCHEMA), ecfg["texts_uri"])

    vqa_manifest = parts["vqav2"][2]
    summary = {
        "images_by_set": dict(Counter(im["eval_set"] for im in images)),
        "distinct_image_sha256": len({im["sha256"] for im in images}),
        "images_without_phash": sum(im["phash"] is None for im in images),
        "texts_by_set": dict(Counter(t["eval_set"] for t in texts)),
        "coco_val2017_images_listed": len(val_rows),
        "coco_val2017_flickr_ids": len({r["flickr_id"] for r in val_rows if r["flickr_id"]}),
        "vqav2_eval_questions": len(vqa_manifest),
        "vqav2_eval_images": len({q["image_id"] for q in vqa_manifest}),
        "cv_bench_by_source": dict(Counter(m["source_dataset"] for m in parts["cv_bench"][2])),
        "mmbench_dev_by_source": dict(Counter(m["source"] for m in parts["mmbench_dev"][2])),
        "textvqa_val_questions": len(parts["textvqa_val"][2]) if "textvqa_val" in parts else 0,
        "textvqa_val_flickr_ids": len(
            {
                im["flickr_id"]
                for im in images
                if im["eval_set"] == "textvqa_val" and im["flickr_id"]
            }
        ),
        "chartqa_test_by_split": dict(
            Counter(m["split"] for m in parts.get("chartqa_test", [[], [], []])[2])
        ),
        "seconds": round(time.time() - start, 1),
    }
    out = Path(ecfg["dir"]) / "summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def load_table(uri: str) -> list[dict]:
    """Rows of `images_uri` or `texts_uri` (decontaminate reads both)."""
    return lance.dataset(uri).to_table().to_pylist()


def val_catalog_rows(cfg: dict) -> list[dict]:
    """COCO val2017 rows (every image), for the fetch plan and coco_val."""
    return catalog.coco_rows(cfg, "val")


def group_web_sources(by_source: dict) -> dict:
    """MMBench gives a web URL, or the image itself as a data: URI, as the source of
    many rows; count those as one group."""
    out: dict[str, int] = {}
    for source, n in by_source.items():
        per_image = source.startswith(("http", "data:")) or len(source) > 40
        key = "web URL or inline image (one per image)" if per_image else source
        out[key] = out.get(key, 0) + n
    return out


def summary_markdown(summary: dict, commit: str) -> str:
    """docs/eval_sets.md: counts only. No eval images or questions are committed."""

    def table(counts: dict, head: str) -> list[str]:
        rows = [f"| {k} | {v:,} |" for k, v in sorted(counts.items())]
        return [f"| {head} | Count |", "| --- | ---: |", *rows, ""]

    return "\n".join(
        [
            "# Eval sets",
            "",
            "Generated by `scripts/modal_pipeline.py --step report` from",
            f"`data/eval/summary.json` on the Modal Volume `cardinal-data` (commit `{commit}`).",
            "The manifests (hashes, questions, answers) stay on the Volume under `data/eval/`",
            "and `data/lance/eval/`. Eval images are never committed or redistributed.",
            "",
            "Every eval image is hashed (sha256 and 64-bit pHash) after the same 512 px",
            "JPEG normalization as training images; the sha256 of the original file is kept",
            "too. Decontamination (stage 4) checks every training row against these.",
            "",
            "## VQAv2 eval subset",
            "",
            "VQAv2 val uses COCO val2014 images, and most val2014 images are in COCO",
            "train2017, which stage 1 trains on. The VQAv2 eval subset therefore uses only",
            "questions whose image is in COCO val2017 (never used for training):",
            f"{summary['vqav2_eval_questions']:,} questions on {summary['vqav2_eval_images']:,} images.",
            "All other VQAv2 val questions are still checked against stage-2 text (13-grams).",
            "",
            "## TextVQA val and ChartQA test (added Nov 26)",
            "",
            f"TextVQA val: {summary.get('textvqa_val_questions', 0):,} questions; its images are",
            "Open Images train images, so training photos with the same Flickr photo id",
            f"({summary.get('textvqa_val_flickr_ids', 0):,} ids) are dropped by decontamination.",
            "ChartQA test: "
            + ", ".join(f"{n:,} {k}" for k, n in summary.get("chartqa_test_by_split", {}).items())
            + " (report the two splits separately).",
            "",
            "## Images hashed per set",
            "",
            *table(summary["images_by_set"], "Eval set"),
            (
                f"Distinct sha256 values: {summary['distinct_image_sha256']:,}. "
                f"Images without a pHash (did not decode): {summary['images_without_phash']}."
            ),
            (
                f"COCO val2017 Flickr photo ids (matched against Open Images and TextCaps): "
                f"{summary['coco_val2017_flickr_ids']:,}."
            ),
            "",
            "## Texts per set (n-gram check)",
            "",
            *table(summary["texts_by_set"], "Eval set"),
            "## CV-Bench rows by source",
            "",
            *table(summary["cv_bench_by_source"], "Source"),
            "## MMBench dev (English) rows by source",
            "",
            "MMBench dev lists a source per row, so its images are hashed and also checked",
            "by pHash against every training source.",
            "",
            *table(group_web_sources(summary["mmbench_dev_by_source"]), "Source"),
        ]
    )
