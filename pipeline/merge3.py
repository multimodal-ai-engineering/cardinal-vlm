"""Stage-3 merge: one stage table and one images table for the tiled fine-tune.

Stage 3 trains on four kinds of rows (configs/track_b_stage3.yaml):

| part        | rows                                             | from                                 |
| ----------- | ------------------------------------------------ | ------------------------------------ |
| documents   | documents, charts, tables at 672 px, reading     | configs/pipeline_stage3_docs.yaml,   |
|             | turns (~150k)                                    | tag `s3_docs_select`                 |
| replay      | a seeded sample of the broadened stage-2 rows    | configs/pipeline_stage2_broad.yaml,  |
|             | (~30% of the mix), so photo skills are kept      | tag `v_dedup_filter_mix`             |
| multiple    | ~25k lettered questions made from short-answer   | stage-2 rows (pipeline/mcq3.py)      |
| choice      | stage-2 turns, CV-Bench and MMBench formats      |                                      |
| text-only   | instruction rows with no image: `sha256` null,   | catalog files in `merge.text_only`,  |
|             | turns in `qa` (maintainer approval 2026-11-30)        | pipeline/text_only.py                |

Every row has already been through its own pipeline: ingest, validate,
dedup, decontaminate against every eval set, score, select. This step only
copies them. The documents and replay rows keep their own image bytes:
the same DocLayNet page can be in both, at 672 px and at 512 px, with
different sha256 keys; each is one image in the merged images table.
Two parts carry new text that stage 4 never saw: text-only rows (no image,
so they skip the image stages) and the multiple-choice prompts. Both are
checked here: a turn is dropped if its question or answer shares a 13-gram
with any eval text, image eval sets and the ARC test sets of the text-only
forgetting eval alike (`clean_text_only`). The multiple-choice images are
stage-2 images, already decontaminated.

Extra parts (v0.3, `merge.extra`): a list of {config, tag}, each a table
that went through its own pipeline up to decontaminate (for example the
synthetic charts of configs/pipeline_v03_charts.yaml). Their rows and images
are copied like the documents. A new licensed source that has its own
pipeline config is added to the mix here, without a code change.

Writes `images_uri` (tag `images`) and `dataset_uri` (tag `variant`,
`v_stage3_mix`), then stats.json like any stage.

    uv run python -m pipeline.merge3 --config configs/pipeline_stage3.yaml
"""

import argparse
import json
import random
import time
from collections import Counter

import lance
import pyarrow.parquet as pq

from pipeline import catalog, decontaminate, evalsets, mcq3
from pipeline.common import load_config, removal, write_stats
from pipeline.lance_io import SCORED_SCHEMA, ImageStore, write_images_stream, write_rows

STAGE = "merge"


def read_rows_without_embedding(uri: str, tag: str) -> tuple[list[dict], int]:
    """Rows of one tagged version, without the 768-float SigLIP embedding.

    Pack does not use it, and as Python lists it would take ~13 GB for the
    517k stage-2 rows. The merged table stores it as null.
    """
    ds = lance.dataset(uri, version=tag)
    columns = [f.name for f in ds.schema if f.name != "embedding"]
    return ds.to_table(columns=columns).to_pylist(), ds.version


def replay_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """`n` rows chosen with a fixed seed, in dataset order."""
    keep = set(random.Random(seed).sample(range(len(rows)), min(n, len(rows))))
    return [r for i, r in enumerate(rows) if i in keep]


def text_only_rows(paths: list[str]) -> list[dict]:
    """Rows with no image. The contract: `sha256` null, turns in `qa`."""
    rows = catalog.read_catalogs(paths) if paths else []
    for row in rows:
        assert row.get("sha256") is None and row.get("qa"), row["id"]
    return rows


def eval_text_ngrams(dcfg: dict) -> set:
    """13-grams of every eval text: the image eval sets' questions and captions
    (the same table stage-4 decontaminate reads) plus the ARC-Easy and
    ARC-Challenge test questions and choices (eval/text_only_eval.py)."""
    texts = [t["text"] for t in evalsets.load_table(dcfg["eval_texts_uri"])]
    for path in dcfg["arc_parquet"]:
        for q in pq.read_table(path, columns=["question", "choices"]).to_pylist():
            texts.append(q["question"])
            texts.append(" ".join([q["question"], *q["choices"]["text"]]))
    return set().union(*(decontaminate.ngrams(t, dcfg["ngram"]) for t in texts))


def clean_text_only(rows: list[dict], eval_ngrams: set, n: int) -> tuple[list, list]:
    """Drop text-only turns whose question or answer shares an n-gram with eval
    text; drop the row when no turn is left. Text-only rows never pass through
    stage 4, so this is their decontamination."""
    kept, removed = [], []
    for row in rows:
        turns = json.loads(row["qa"])
        clean = [t for t in turns
                 if not (decontaminate.ngrams(f"{t[0]} {t[1]}", n) & eval_ngrams)]  # fmt: skip
        if clean or not turns:  # a row with no turns (a caption only) has nothing to check
            kept.append(row | {"qa": json.dumps(clean)})
        if len(clean) < len(turns):
            removed.append(removal(row, "eval_text_ngram" if clean else "eval_text_ngram_row"))
    return kept, removed


def image_batches(parts: list[tuple[list[dict], ImageStore]], batch_size: int = 512):
    """Image-table rows for every distinct sha256, read from the store each part came from."""
    seen = set()
    for rows, store in parts:
        first = {}
        for row in rows:
            if row["sha256"] not in seen:
                first.setdefault(row["sha256"], row)
        seen.update(first)
        keys = list(first)
        for start in range(0, len(keys), batch_size):
            batch = keys[start : start + batch_size]
            datas = store.get(batch)
            yield [
                {"sha256": k, "image": d, "width": first[k]["width"], "height": first[k]["height"],
                 "source": first[k]["source"], "license": first[k]["license"],
                 "url": first[k]["url"]}
                for k, d in zip(batch, datas, strict=True)
            ]  # fmt: skip


def run(cfg: dict, configs_dir: str = "configs") -> dict:
    """`configs_dir` holds the two input configs (Modal ships them to /root/configs)."""
    start = time.time()
    mcfg = cfg[STAGE]
    docs_cfg, replay_cfg = (
        load_config(f"{configs_dir}/{mcfg[k]['config']}") for k in ("docs", "replay")
    )
    docs, docs_version = read_rows_without_embedding(docs_cfg["dataset_uri"], mcfg["docs"]["tag"])
    stage2, replay_version = read_rows_without_embedding(
        replay_cfg["dataset_uri"], mcfg["replay"]["tag"]
    )
    replay = replay_sample(stage2, mcfg["replay"]["rows"], cfg["seed"])
    extra_parts, extra_stats = [], []
    for part in mcfg.get("extra") or []:
        part_cfg = load_config(f"{configs_dir}/{part['config']}")
        rows, version = read_rows_without_embedding(part_cfg["dataset_uri"], part["tag"])
        extra_parts.append((rows, ImageStore(part_cfg["images_uri"])))
        extra_stats.append({"uri": part_cfg["dataset_uri"], "tag": part["tag"],
                            "version": version, "rows": len(rows)})  # fmt: skip
    text_only = text_only_rows(mcfg.get("text_only") or [])
    choice, choice_stats = [], None
    if mcfg.get("multiple_choice"):
        choice, choice_stats = mcq3.build(stage2, mcfg["multiple_choice"], cfg["seed"])

    # New text (text-only turns, multiple-choice prompts) never went through
    # stage 4: check it against every eval text here.
    text_only_removed, choice_removed = [], []
    if text_only or choice:
        dcfg = mcfg["text_only_decontaminate"]
        eval_ngrams = eval_text_ngrams(dcfg)
        text_only, text_only_removed = clean_text_only(text_only, eval_ngrams, dcfg["ngram"])
        choice, choice_removed = clean_text_only(choice, eval_ngrams, dcfg["ngram"])
    if choice_stats is not None:
        choice_stats["rows_after_eval_ngram_check"] = len(choice)
        choice_stats["rows_dropped_eval_ngram"] = len(choice_removed)
        choice_stats["correct_letter_after_check"] = dict(
            sorted(Counter(mcq3.correct_letter(r) for r in choice).items())
        )

    stage2_images = ImageStore(replay_cfg["images_uri"])
    parts = [(docs, ImageStore(docs_cfg["images_uri"])), (replay, stage2_images),
             (choice, stage2_images), *extra_parts]  # fmt: skip
    images_ds, images_written, repeats = write_images_stream(
        image_batches(parts), cfg["images_uri"]
    )

    extra = [r for rows_, _ in extra_parts for r in rows_]
    rows = docs + replay + choice + text_only + extra
    ids = Counter(r["id"] for r in rows)
    duplicates = [i for i, n in ids.items() if n > 1]
    assert not duplicates, f"row ids in more than one part: {duplicates[:5]}"
    ds = write_rows(rows, cfg["dataset_uri"], mcfg["variant"], schema=SCORED_SCHEMA)

    stats = {
        "input": {
            "docs": {
                "uri": docs_cfg["dataset_uri"],
                "tag": mcfg["docs"]["tag"],
                "version": docs_version,
                "rows": len(docs),
            },
            "replay": {
                "uri": replay_cfg["dataset_uri"],
                "tag": mcfg["replay"]["tag"],
                "version": replay_version,
                "rows_available": len(stage2),
                "rows": len(replay),
            },
            "text_only": {
                "catalogs": mcfg.get("text_only") or [],
                "rows": len(text_only),
                "rows_with_turns_dropped": sum(
                    r["reason"] == "eval_text_ngram" for r in text_only_removed
                ),
                "rows_dropped": sum(
                    r["reason"] == "eval_text_ngram_row" for r in text_only_removed
                ),
            },
        },
        "extra": extra_stats,
        "output_version": ds.version,
        "output_tag": mcfg["variant"],
        "images_version": images_ds.version,
        "images_written": images_written,
        "image_repeats_not_stored": repeats,
        "multiple_choice": choice_stats,
        "multiple_choice_removed": choice_removed,
        "rows_in": len(docs) + len(stage2) + len(text_only) + len(extra),
        "rows_out": len(rows),
        "share": {
            k: round(len(v) / len(rows), 4)
            for k, v in (
                ("docs", docs),
                ("replay", replay),
                ("multiple_choice", choice),
                ("text_only", text_only),
                ("extra", extra),
            )
        },
        "rows_by_source": dict(Counter(r["source"] for r in rows)),
        "seconds": round(time.time() - start, 2),
    }
    # The removed-image grid needs an image; text-only removals are listed here instead.
    stats["text_only_removed"] = text_only_removed
    return write_stats(cfg, STAGE, stats, removed=[], images=ImageStore(cfg["images_uri"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-3 merge: documents + replay + text-only.")
    parser.add_argument("--config", default="configs/pipeline_stage3.yaml")
    stats = run(load_config(parser.parse_args().config))
    print(f"merge: {stats['rows_out']} rows {stats['share']} -> tag {stats['output_tag']}")


if __name__ == "__main__":
    main()
