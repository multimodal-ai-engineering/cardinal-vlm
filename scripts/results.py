"""`make results`: the results tables in README.md, RESULTS.md and the model card, from run logs.

No hand-typed numbers. This script reads
runs/track_b_evals.jsonl and runs/text_only_evals.jsonl (one line per finished
eval, written by scripts/modal_train.py and scripts/modal_text_eval.py), keeps the
latest full-size eval (no --limit) per run and task, and writes one markdown
block between markers in each target file that has them:

    <!-- results:start --> ... <!-- results:end -->   every run (RESULTS.md)
    <!-- release:start --> ... <!-- release:end -->   the release vs. SmolVLM (README, model card)
    <!-- stages:start -->  ... <!-- stages:end -->    how the release was trained (README, model card)

GPU-hours in the stages block come from runs/stage_hours.json, which sums every
segment of a resumed run; meta.json times cover only the last one. COSTS.md is a
local spend ledger that is not in the repo; when it is present, this script
rebuilds runs/stage_hours.json from it.

Which runs appear, in which order and under which label, is the RUNS list
below. Each column names the run's commit, so a reader can check out the code
that produced it. Runs evaluated from a dirty tree are marked with *.
"""

import argparse
import json
from pathlib import Path

LOGS = (Path("runs/track_b_evals.jsonl"), Path("runs/text_only_evals.jsonl"))
TARGETS = (Path("README.md"), Path("RESULTS.md"), Path("docs/model_card.md"))
COSTS = Path("COSTS.md")
STAGE_HOURS = Path("runs/stage_hours.json")

# (label, run_id). External baselines appear once their evals are logged.
RUNS = [
    ("SmolLM2-360M base", "smollm2-360m-base@f8027fd0"),
    ("SmolVLM-256M", "ext_smolvlm-256m"),
    ("SmolVLM-500M", "ext_smolvlm-500m"),
    ("Cardinal stage 2", "track_b_stage2-20261130-115533-s0"),
    ("Cardinal stage 3", "track_b_stage3-20261202-102534-s0"),
    ("Cardinal stage 3b (v0.1)", "track_b_stage3b-20261202-191835-s0"),
    ("v0.3 stage 2", "track_b_v03_stage2-20261204-090219-s0"),
    ("v0.3 stage 3", "track_b_v03_stage3-20261204-134703-s0"),
    ("v0.3 stage 3b", "track_b_v03_stage3b-20261204-175635-s0"),
    ("v0.3.1 A/B top 4", "track_b_v031_ab_top4-20261207-105015-smoke1500-s0"),
    ("v0.3.1 A/B all 12", "track_b_v031_ab_all12-20261207-105215-smoke1500-s0"),
    ("v0.3.1 stage 3b", "track_b_v031_stage3b-20261207-204435-s0"),
    ("v0.3.2 stage 3c", "track_b_v032_stage3c-20261208-153003-s0"),
]

# The released model and the baselines it is compared with.
RELEASE = ("Cardinal v0.3.2", "track_b_v032_stage3c-20261208-153003-s0")
BASELINES = [("SmolVLM-256M", "ext_smolvlm-256m"), ("SmolVLM-500M", "ext_smolvlm-500m")]

# The training stages behind the release, in order: (stage, run_id, what it learns).
STAGES = [
    ("1", "track_b_v03_stage1-20261203-161913-s0",
     "Connector only: image-caption pairs"),
    ("2", "track_b_v03_stage2-20261204-090219-s0",
     "Connector and language model: captions, questions, conversations"),
    ("3", "track_b_v03_stage3-20261204-134703-s0",
     "Documents, tables, charts, multiple choice, text-only data, tiled pages; top 4 encoder blocks"),
    ("3b", "track_b_v031_stage3b-20261207-204435-s0",
     "180k synthetic scanned pages for exact reading; all 12 encoder blocks"),
    ("3c", "track_b_v032_stage3c-20261208-153003-s0",
     "Text in photos at tile resolution, wider synthetic charts, replay of 3b"),
]  # fmt: skip

# (row label, task, metric key, scale, format)
METRICS = [
    ("Scanned pages, exact match (held out)", "synth_pages", "synth_pages_exact_match", 100, "{:.1f}"),
    ("Scanned pages 1536 px, exact match", "synth_pages_hires", "synth_pages_exact_match", 100, "{:.1f}"),
    ("Charts and tables, relaxed (held out)", "synth_charts", "synth_charts_relaxed_accuracy", 100, "{:.1f}"),
    ("TextVQA", "textvqa", "textvqa_accuracy", 100, "{:.1f}"),
    ("ChartQA, relaxed", "chartqa", "chartqa_relaxed_accuracy", 100, "{:.1f}"),
    ("VQAv2", "vqav2", "vqav2_accuracy", 100, "{:.1f}"),
    ("COCO captions, CIDEr", "coco_captions", "cider", 100, "{:.1f}"),
    ("MMBench, circular", "mmbench", "mmbench_circular_accuracy", 100, "{:.1f}"),
    ("CV-Bench", "cv_bench", "cv_bench_accuracy", 100, "{:.1f}"),
    ("ARC, text only (acc_norm mean)", "text_only", "arc_mean_acc_norm", 100, "{:.1f}"),
]  # fmt: skip


def latest_evals(paths=LOGS) -> dict:
    """{(run_id, task): row}, the last full-size row in log order."""
    rows = {}
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("limit") is None:
                rows[(row["run_id"], row["task"])] = row
    return rows


def cell(row: dict | None, key: str, scale: float, fmt: str) -> str:
    if row is None or row.get(key) is None:
        return "-"
    return fmt.format(row[key] * scale)


def commit_of(evals: dict, run_id: str) -> str:
    rows = [r for (rid, _), r in evals.items() if rid == run_id]
    if not rows:
        return "-"
    commit = rows[-1].get("commit", "").removesuffix("-dirty")[:7]
    return commit + ("*" if any(r.get("git_dirty") for r in rows) else "")


def table(evals: dict) -> str:
    runs = [(label, rid) for label, rid in RUNS if any(k[0] == rid for k in evals)]
    lines = [
        "| Eval | " + " | ".join(label for label, _ in runs) + " |",
        "| --- | " + " | ".join("---:" for _ in runs) + " |",
    ]
    for label, task, key, scale, fmt in METRICS:
        cells = [cell(evals.get((rid, task)), key, scale, fmt) for _, rid in runs]
        if all(c == "-" for c in cells):
            continue
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("| Commit | " + " | ".join(commit_of(evals, rid) for _, rid in runs) + " |")
    note = ("\nGenerated by `make results` from runs/track_b_evals.jsonl and "
            "runs/text_only_evals.jsonl. * evaluated from a tree with uncommitted changes.")  # fmt: skip
    return "\n".join(lines) + "\n" + note


def release_table(evals: dict) -> str:
    """The release next to the baselines, and how many evals it leads the first one on."""
    runs = [RELEASE, *BASELINES]
    lines = ["| Eval | " + " | ".join(label for label, _ in runs) + " |",
             "| --- | " + " | ".join("---:" for _ in runs) + " |"]  # fmt: skip
    ahead = compared = 0
    for label, task, key, scale, fmt in METRICS:
        rows = [evals.get((rid, task)) for _, rid in runs]
        lines.append(f"| {label} | " + " | ".join(cell(r, key, scale, fmt) for r in rows) + " |")
        ours, base = rows[0], rows[1]
        if ours and base and ours.get(key) is not None and base.get(key) is not None:
            compared += 1
            ahead += ours[key] > base[key]
    note = (f"\n{RELEASE[0]} is ahead of {BASELINES[0][0]} on {ahead} of {compared} evals. "
            "Generated by `make results` from runs/track_b_evals.jsonl and runs/text_only_evals.jsonl.")  # fmt: skip
    return "\n".join(lines) + "\n" + note


def cost_rows(path: Path = COSTS) -> list[tuple[str, float]]:
    """(run id cell, GPU-hours) for every dated row of the local ledger COSTS.md."""
    import re

    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("| 20"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        hours = re.search(r"[\d.]+", cells[4])
        if hours:
            rows.append((cells[1], float(hours.group())))
    return rows


def stage_hours(rows: list[tuple[str, float]]) -> dict[str, float]:
    """Training GPU-hours per stage run: its own ledger row, or its "(partial)" and
    "(resumed)" rows. A run's eval rows are not training and are left out."""
    hours = {}
    for _, rid, _ in STAGES:
        mine = [h for cell_id, h in rows
                if cell_id == rid or cell_id in (f"{rid} (partial)", f"{rid} (resumed)")]  # fmt: skip
        hours[rid] = round(sum(mine), 3)
    return hours


def stages_table(hours: dict[str, float], runs_dir: Path = Path("runs")) -> str:
    """Steps and rows from each stage's meta.json; GPU-hours from runs/stage_hours.json."""
    lines = ["| Stage | What it learns | Steps | Packed rows | A100 hours |",
             "| --- | --- | ---: | ---: | ---: |"]  # fmt: skip
    for stage, rid, what in STAGES:
        meta = json.loads((runs_dir / rid / "meta.json").read_text())
        lines.append(f"| {stage} | {what} | {meta['steps']:,} | {meta['packed_rows']:,} "
                     f"| {hours[rid]:.1f} |")  # fmt: skip
    lines.append(f"| Total | | | | {sum(hours[rid] for _, rid, _ in STAGES):.1f} |")
    params = json.loads((runs_dir / STAGES[-1][1] / "meta.json").read_text())["params"]
    note = (f"\nParameters: {params / 1e6:.1f}M (runs/{STAGES[-1][1]}/meta.json). "
            "Training only; evals and data processing are not counted. "
            "Generated by `make results` from runs/*/meta.json and runs/stage_hours.json.")  # fmt: skip
    return "\n".join(lines) + "\n" + note


def replace_block(text: str, name: str, block: str) -> str:
    """Put `block` between the name's markers; text without them is returned unchanged."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if start not in text:
        return text
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{block}\n{end}{tail}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if a target is out of date")
    args = parser.parse_args()
    evals = latest_evals()
    if COSTS.exists() and not args.check:
        STAGE_HOURS.write_text(json.dumps(stage_hours(cost_rows()), indent=2) + "\n")
    blocks = {"results": table(evals), "release": release_table(evals),
              "stages": stages_table(json.loads(STAGE_HOURS.read_text()))}  # fmt: skip
    stale = []
    for path in TARGETS:
        text = path.read_text()
        new = text
        for name, block in blocks.items():
            new = replace_block(new, name, block)
        if new != text:
            stale.append(str(path))
            if not args.check:
                path.write_text(new)
    if args.check and stale:
        raise SystemExit(f"out of date: {', '.join(stale)}; run `make results`")
    for name, block in blocks.items():
        print(f"## {name}\n{block}\n")


if __name__ == "__main__":
    main()
