"""Stage-3b merge: synthetic pages plus a replay sample of the stage-3 table.

Stage 3b is a short fine-tune of the stage-3 checkpoint that teaches exact
reading of printed text (configs/track_b_stage3b.yaml). It trains on two parts:

| part      | rows    | from                                                       |
| --------- | ------- | ---------------------------------------------------------- |
| synthetic | ~60k    | configs/pipeline_stage3b_synth.yaml, tag `decontaminated`  |
| pages     |         | (pipeline/synth_pages.py, then ingest..decontaminate)      |
| replay    | 40,000  | configs/pipeline_stage3.yaml, tag `v_stage3_mix`: a seeded |
|           |         | sample, so the model keeps what stage 3 taught             |

The replay sample is stratified: each part of the stage-3 table (documents,
stage-2 replay, multiple choice, text-only; docs/stage3_data.md) keeps its
share of the 307,070 rows, so stage 3b sees the same mix in small.

The synthetic rows went through the standard decontaminate stage, which
checks images and questions. Their answers are new text too (whole-page
transcriptions), so this step also drops any turn whose question or answer
shares a 13-gram with an eval text, as merge3 does for text-only rows. The
replay rows are already checked.

Writes `images_uri` (tag `images`) and `dataset_uri` (tag `v_stage3b_mix`),
then stats.json like any stage.

    uv run python -m pipeline.merge3b --config configs/pipeline_stage3b.yaml
"""

import argparse
import random
import time
from collections import Counter

from pipeline import merge3
from pipeline.common import load_config, write_stats
from pipeline.lance_io import SCORED_SCHEMA, ImageStore, write_images_stream, write_rows

STAGE = "merge"
PARTS = ("pages", "docs", "stage2_replay", "multiple_choice", "text_only")


def part_of(row: dict) -> str:
    """Which part of the stage-3 table a row belongs to (pipeline/merge3.py)."""
    if row["sha256"] is None:
        return "text_only"
    if row["id"].startswith("mc/"):
        return "multiple_choice"
    if row["source"].startswith("s3b_"):  # synthetic pages (replay from the v0.3.1 mix, v0.3.2)
        return "pages"
    if row["source"].startswith(("s3_", "s3v_")):  # s3v_: v0.3 synthetic charts count as documents
        return "docs"
    return "stage2_replay"


def part_quotas(available: Counter, n: int) -> dict:
    """Rows per part, proportional to `available` and summing to n. Rounding
    leftovers go to the parts with the largest remainders."""
    total = sum(available.values())
    exact = {p: n * available[p] / total for p in available}
    quotas = {p: int(x) for p, x in exact.items()}
    for p in sorted(exact, key=lambda p: exact[p] - quotas[p], reverse=True)[
        : n - sum(quotas.values())
    ]:
        quotas[p] += 1
    return quotas


def stratified_sample(rows: list[dict], n: int, seed: int) -> tuple[list[dict], dict]:
    """n rows with each part at its share, chosen with a fixed seed, in dataset order."""
    by_part: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        by_part.setdefault(part_of(row), []).append(i)
    quotas = part_quotas(Counter({p: len(ix) for p, ix in by_part.items()}), n)
    keep = set()
    for part in sorted(by_part):
        keep.update(random.Random(f"{seed}/{part}").sample(by_part[part], quotas[part]))
    return [r for i, r in enumerate(rows) if i in keep], quotas


def run(cfg: dict, configs_dir: str = "configs") -> dict:
    """`configs_dir` holds the two input configs (Modal ships them to /root/configs)."""
    start = time.time()
    mcfg = cfg[STAGE]
    # `synth` is one new source or, since v0.3.2, a list of them.
    sources = mcfg["synth"] if isinstance(mcfg["synth"], list) else [mcfg["synth"]]
    stage3_cfg = load_config(f"{configs_dir}/{mcfg['replay']['config']}")
    stage3, stage3_version = merge3.read_rows_without_embedding(
        stage3_cfg["dataset_uri"], mcfg["replay"]["tag"]
    )
    replay, quotas = stratified_sample(stage3, mcfg["replay"]["rows"], cfg["seed"])

    dcfg = mcfg["text_decontaminate"]
    eval_ngrams = merge3.eval_text_ngrams(dcfg)
    synth, synth_removed, inputs, parts = [], [], [], []
    for src in sources:
        src_cfg = load_config(f"{configs_dir}/{src['config']}")
        rows_in, version = merge3.read_rows_without_embedding(src_cfg["dataset_uri"], src["tag"])
        kept, removed = merge3.clean_text_only(rows_in, eval_ngrams, dcfg["ngram"])
        synth += kept
        synth_removed += removed
        parts.append((kept, ImageStore(src_cfg["images_uri"])))
        inputs.append({"uri": src_cfg["dataset_uri"], "tag": src["tag"], "version": version,
                       "rows": len(rows_in)})  # fmt: skip
    synth_in = sum(i["rows"] for i in inputs)

    parts.append(([r for r in replay if r["sha256"]], ImageStore(stage3_cfg["images_uri"])))
    images_ds, images_written, repeats = write_images_stream(
        merge3.image_batches(parts), cfg["images_uri"]
    )

    rows = synth + replay
    duplicates = [i for i, n in Counter(r["id"] for r in rows).items() if n > 1]
    assert not duplicates, f"row ids in both parts: {duplicates[:5]}"
    ds = write_rows(rows, cfg["dataset_uri"], mcfg["variant"], schema=SCORED_SCHEMA)

    stats = {
        "input": {
            "synth": inputs[0] if len(inputs) == 1 else inputs,
            "replay": {
                "uri": stage3_cfg["dataset_uri"],
                "tag": mcfg["replay"]["tag"],
                "version": stage3_version,
                "rows_available": len(stage3),
                "rows": len(replay),
                "rows_by_part": quotas,
                "available_by_part": dict(Counter(part_of(r) for r in stage3)),
            },
        },
        "synth_turns_dropped_eval_ngram": sum(
            r["reason"] == "eval_text_ngram" for r in synth_removed
        ),
        "synth_rows_dropped_eval_ngram": sum(
            r["reason"] == "eval_text_ngram_row" for r in synth_removed
        ),
        "output_version": ds.version,
        "output_tag": mcfg["variant"],
        "images_version": images_ds.version,
        "images_written": images_written,
        "image_repeats_not_stored": repeats,
        "rows_in": synth_in + len(stage3),
        "rows_out": len(rows),
        "share": {
            "synth": round(len(synth) / len(rows), 4),
            **{p: round(quotas.get(p, 0) / len(rows), 4) for p in PARTS},
        },
        "rows_by_source": dict(Counter(r["source"] for r in rows)),
        "seconds": round(time.time() - start, 2),
        "synth_removed": synth_removed,
    }
    return write_stats(cfg, STAGE, stats, removed=[], images=ImageStore(cfg["images_uri"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-3b merge: synthetic pages + replay.")
    parser.add_argument("--config", default="configs/pipeline_stage3b.yaml")
    stats = run(load_config(parser.parse_args().config))
    print(f"merge: {stats['rows_out']} rows {stats['share']} -> tag {stats['output_tag']}")


if __name__ == "__main__":
    main()
