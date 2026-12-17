"""Write docs/data_report.md from the stats of the last pipeline run.

Every number in the report is read from runs/pipeline/<stage>/stats.json (and
load/bench.json), which record the commit, seed and config of the run.

    uv run python -m pipeline.report --config configs/pipeline.yaml --out docs/data_report.md

The full run (scripts/modal_pipeline.py) writes one section per config into
one file, and copies each removed.png into `--grids-dir` so the links work
in the repo (runs/ is not committed).
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from pipeline.common import git_commit, load_config

STAGES = ["ingest", "validate", "dedup", "decontaminate", "score", "select", "pack", "load"]


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def tag_version(tag, version) -> str:
    return "-" if tag is None and version is None else f"{tag or ''} (v{version})"


def grid_path(runs: Path, stage: str, grids_dir: Path | None) -> Path:
    """Where the stage's removed.png is linked from: a copy in grids_dir, if given."""
    grid = runs / stage / "removed.png"
    if grids_dir is None or not grid.exists():
        return grid
    grids_dir.mkdir(parents=True, exist_ok=True)
    copy = grids_dir / f"{stage}_removed.png"
    shutil.copyfile(grid, copy)
    for extra in sorted((runs / stage).glob("removed_*.png")):  # per-source grids (select)
        shutil.copyfile(extra, grids_dir / f"{stage}_{extra.name}")
    return copy


def stage_table(stats: dict, runs: Path, out_dir: Path, grids_dir: Path | None = None) -> list[str]:
    lines = [
        "| Stage | Input | Output | Rows in | Rows out | Removed | Grid |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for stage in STAGES:
        s = stats.get(stage)
        if not s:
            lines.append(f"| {stage} | not run | | | | | |")
            continue
        removed = sum(s["removed_by_reason"].values())
        grid = os.path.relpath(grid_path(runs, stage, grids_dir), out_dir)
        lines.append(
            f"| {stage} | {tag_version(s.get('input_tag'), s.get('input_version'))} "
            f"| {tag_version(s.get('output_tag'), s.get('output_version'))} "
            f"| {s['rows_in']:,} | {s['rows_out']:,} | {removed:,} | [removed.png]({grid}) |"
        )
    return lines


def reasons_table(stats: dict) -> list[str]:
    lines = ["| Stage | Reason | Rows |", "| --- | --- | ---: |"]
    for stage in STAGES:
        s = stats.get(stage)
        for reason, n in sorted((s or {}).get("removed_by_reason", {}).items()):
            lines.append(f"| {stage} | {reason} | {n:,} |")
    return lines


def decontaminate_lines(s: dict) -> list[str]:
    n = s["config"]["ngram"]
    by_set = s.get("removed_by_reason_and_eval_set")
    extra = []
    if by_set:
        extra = ["", "| Reason / eval set | Rows |", "| --- | ---: |"]
        extra += [f"| {k} | {v:,} |" for k, v in sorted(by_set.items())]
    if "qa_turns_dropped" in s:
        extra = [
            (
                f"- QA turns dropped ({n}-gram overlap of the question with eval text): "
                f"{s['qa_turns_dropped']:,} on {s['rows_with_qa_turns_dropped']:,} kept rows. "
                f"Rows dropped with no turn left: {s.get('rows_removed_all_questions_matched', 0)}."
            ),
            *extra,
        ]
    return [
        f"- Rows dropped for an eval image (sha256 or pHash): {s['rows_removed_image_hash']}.",
        (
            "- Rows dropped because every caption matched eval text: "
            f"{s['rows_removed_all_captions_matched']}."
        ),
        (
            f"- Captions dropped from kept rows ({n}-gram overlap, or exact match for eval "
            f"captions under {n} words): {s['captions_dropped']} on "
            f"{s['rows_with_captions_dropped']} rows."
        ),
        f"- COCO train/val image id overlap: {s['coco_train_val_id_overlap']}.",
        *extra,
    ]


def select_source_lines(select: dict, grids_dir: Path | None, out_dir: Path) -> list[str]:
    """Removals per reason and source, as rows and as a share of the source's scored rows."""
    by = select.get("removed_by_reason_and_source")
    if not by:
        return []
    scored = select["scored_rows_by_source"]
    sources = sorted(scored)
    lines = [
        "Removals by reason and source (share of the source's scored rows in brackets).",
        "",
        "| Reason | " + " | ".join(sources) + " |",
        "| --- |" + " ---: |" * len(sources),
    ]
    for reason, counts in sorted(by.items()):
        cells = [f"{counts.get(s, 0):,} ({counts.get(s, 0) / scored[s]:.1%})" for s in sources]
        lines.append(f"| {reason} | " + " | ".join(cells) + " |")
    lines.append("| scored rows | " + " | ".join(f"{scored[s]:,}" for s in sources) + " |")
    cut = select.get("siglip_cos_per_source")
    if cut:
        lines += [
            "",
            (
                f"Per-source similarity cut (lowest {select['config']['siglip_cos_drop_fraction']:.0%} "
                "of each source):"
            ),
            "",
            "| Source | Scored rows | Dropped | Highest dropped cos | Lowest kept cos | Grid |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for source, c in cut.items():
            if source.startswith("_"):
                continue  # run-level note, e.g. _caption_only, printed below
            name = f"select_removed_siglip_{source}.png"
            grid = os.path.relpath(grids_dir / name, out_dir) if grids_dir else name
            lines.append(
                f"| {source} | {c['scored_rows']:,} | {c['dropped']:,} | {c['max_dropped_cos']} "
                f"| {c['min_kept_cos']} | [grid]({grid}) |"
            )
        note = cut.get("_caption_only")
        if note:
            lines += [
                "",
                (
                    f"Caption-only cut: {note['rows_kept_without_caption']:,} rows below the cut kept "
                    "their other turns without the caption; "
                    f"{note['caption_only_rows_dropped']:,} caption-only rows were dropped."
                ),
            ]
    return lines


def variants_table(select: dict, pack: dict | None) -> list[str]:
    lines = [
        "| Variant | Rows | By source | Packed rows | Tokens | Answer tokens | Fill |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for tag, v in select["variants"].items():
        p = (pack or {}).get("variants", {}).get(tag, {})
        sources = ", ".join(f"{k} {n:,}" for k, n in sorted(v["rows_by_source"].items()))
        lines.append(
            f"| {tag} | {v['rows']:,} | {sources} | {p.get('packed_rows', '-')} "
            f"| {p.get('tokens', '-')} | {p.get('answer_tokens', '-')} "
            f"| {p.get('fill', '-')} |"
        )
    return lines


def bench_lines(bench: dict) -> list[str]:
    lines = [
        (
            f"Variant `{bench['variant']}`, batch size {bench['batch_size']}, "
            f"{bench['num_workers']} workers, mean of {bench['repeats']} epochs after one "
            f"warm-up epoch, on {bench['machine']}. A sample is {bench['sample']}."
        ),
        "",
        "| Loader | Samples/s | Images/s | Epoch seconds |",
        "| --- | ---: | ---: | --- |",
    ]
    for name in ("lance", "image_folder_jsonl"):
        r = bench[name]
        lines.append(
            f"| {name} | {r['samples_per_second_mean']} | {r['images_per_second_mean']} "
            f"| {', '.join(str(x) for x in r['epoch_seconds'])} |"
        )
    return lines


# Measured with `du -sh data/lance/sample.lance` on the last run of the old layout
# (commit 44fa07b, SAMPLE=2000, seed 0), before the images table existed.
BYTES_BEFORE_SPLIT = 2.7e9


def dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def measure_storage(cfg: dict, runs: Path) -> dict:
    """Bytes on disk per Lance dataset, recorded to runs/pipeline/storage.json."""
    uris = {
        "images": cfg["images_uri"],
        "stage tables": cfg["dataset_uri"],
        "packed": cfg["pack"]["packed_uri"],
        "eval manifest": cfg["eval_manifest_uri"],
    }
    sizes = {name: dir_bytes(Path(uri)) for name, uri in uris.items()}
    storage = {"commit": git_commit(), "bytes": sizes, "uris": uris}
    (runs / "storage.json").write_text(json.dumps(storage, indent=2) + "\n")
    return storage


def storage_lines(storage: dict, ingest: dict | None) -> list[str]:
    lines = []
    if ingest and "images_written" in ingest and "catalogs" in ingest:
        lines += [
            (
                f"Ingest wrote {ingest['images_written']:,} distinct images to the images "
                f"table for {ingest['rows_out']:,} rows. Rows whose download failed: "
                f"{sum(ingest['rows_missing_image'].values()):,} "
                f"({ingest['rows_missing_image']}). Stage versions hold the sha256 key only."
            ),
            "",
        ]
    elif ingest and "images_written" in ingest:
        lines += [
            (
                f"Ingest wrote {ingest['images_written']:,} distinct images to the images "
                f"table for {ingest['rows_out']:,} rows. "
                f"{ingest['image_repeats_not_stored']} repeated sha256 values were not "
                "stored again. Stage versions hold the sha256 key only."
            ),
            "",
            (
                "Before this split (commit 44fa07b), each of the nine tagged versions in "
                "`data/lance/sample.lance` held its own copy of the image bytes, and the "
                f"dataset measured {BYTES_BEFORE_SPLIT / 1e9:.1f} GB (`du -sh`, same sample)."
            ),
            "",
        ]
    lines += ["| Dataset | URI | MB on disk |", "| --- | --- | ---: |"]
    for name, n in storage["bytes"].items():
        lines.append(f"| {name} | `{storage['uris'][name]}` | {n / 1e6:,.1f} |")
    lines.append(f"| total | | {sum(storage['bytes'].values()) / 1e6:,.1f} |")
    return lines


def build(
    cfg: dict,
    out_path: Path,
    title: str = "# Data pipeline report",
    grids_dir: Path | None = None,
    level: str = "##",
) -> str:
    runs = Path(cfg["runs_dir"])
    stats = {stage: read_json(runs / stage / "stats.json") for stage in STAGES}
    first = next((s for s in stats.values() if s), {})
    where = (
        f"The removed.png grids are copied to `{grids_dir}`."
        if grids_dir
        else "The removed.png grids live under `runs/`, which is not committed. "
        "The links work in a local checkout after `make pipeline`."
    )
    lines = [
        title,
        "",
        (
            f"Generated by `pipeline.report` from `{runs}/*/stats.json`. "
            f"Commit `{first.get('commit', 'none')}`, seed {first.get('seed')}."
        ),
        where,
        "",
        f"{level} Rows per stage",
        "",
        *stage_table(stats, runs, out_path.parent, grids_dir),
        "",
        f"{level} Removed by reason",
        "",
        *reasons_table(stats),
        "",
    ]
    if stats["decontaminate"]:
        lines += [f"{level} Decontamination", "", *decontaminate_lines(stats["decontaminate"]), ""]
    if stats["select"]:
        lines += [f"{level} Variants", "", *variants_table(stats["select"], stats["pack"]), ""]
        source_lines = select_source_lines(stats["select"], grids_dir, out_path.parent)
        if source_lines:
            lines += [f"{level} Select by source", "", *source_lines, ""]
    storage = measure_storage(cfg, runs)
    lines += [f"{level} Storage", "", *storage_lines(storage, stats["ingest"]), ""]
    bench = read_json(runs / "load" / "bench.json")
    if bench:
        lines += [f"{level} Loader benchmark", "", *bench_lines(bench), ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the data pipeline report.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--out", default="docs/data_report.md")
    args = parser.parse_args()
    out = Path(args.out)
    out.write_text(build(load_config(args.config), out))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
