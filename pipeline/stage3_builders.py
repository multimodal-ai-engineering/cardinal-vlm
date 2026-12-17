"""Stage-3 rows: documents, charts and tables at high resolution, with reading turns.

Stage 3 fine-tunes the stage-2 model with image tiling (up to 3x3 tiles of
224 px plus a global view), so the model can read. These rows come from the
same license-approved sources as stage 2, re-read from their parquet files
and stored at a larger `catalog.max_side` (configs/pipeline_stage3_docs.yaml
says why 672). The turns now ask for the text: the reading turns that stage
2 deferred, plus new programmatic reading turns built from each source's
ground truth.

| kind          | sources                         | turns                                             |
| ------------- | ------------------------------- | ------------------------------------------------- |
| qa            | Cauldron / FineVision QA        | the row's (user, assistant) pairs, all kinds,     |
|               | (robut_wtq, tat_qa, finqa,      | shuffled, at most `max_qa_turns`                  |
|               | plotqa, mapqa)                  |                                                   |
| synthchartnet | SynthChartNet                   | chart type; the chart's table as Markdown         |
| synthcodenet  | SynthCodeNet                    | transcribe the code                               |
| doclaynet     | DocLayNet v1.1                  | page type; read the title, header, footer,        |
|               |                                 | caption, and paragraphs (text from `pdf_cells`)   |
| pubtabnet     | PubTabNet (HTML)                | row and column counts; column headers; cell       |
|               |                                 | lookups; the table as Markdown                    |
| tat_dqa       | TAT-DQA (FineVision copy)       | the human QA pairs, FineVision's answer template  |
|               |                                 | removed (maintainer decision 2026-11-30)               |

Legibility (pipeline/legibility.py) is the same idea as stage 2 with a
larger `side`: the long side of the 3x3 tile grid (672 px). Where the text
size is known (DocLayNet cell boxes, PubTabNet row counts, code lines) a turn
is kept only if its glyphs are at least `min_text_px` tall at that size. The
rest goes to `catalog.dir/deferred/<source>.parquet`, like stage 2.

Sampling can avoid the images stage 2 trained on, so stage 3 adds new images:
`avoid_rows` re-draws the stage-2 sample of a source (same seed, same row
count) and samples from the rest; `file_offset` skips the parquet files
stage 2 read.

Decontamination needs one more thing. Eval images are stored at 512 px, so
the sha256 of a 672 px copy can never equal an eval image's. For every kept
image the builder also normalizes the original file exactly as eval images
were (`catalog.eval_side`) and writes that sha256 and pHash to
`build_dir/eval_side/<source>.parquet`; decontaminate checks them too.
"""

import ast
import json
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import legibility
from pipeline import stage2_builders as s2
from pipeline.catalog import write_catalog
from pipeline.common import decode_image, normalize_image, phash_hex, sha256_hex
from pipeline.fetch import shard_record, write_shard

COLUMNS = s2.COLUMNS | {
    "doclaynet": ["image", "category_id", "bboxes", "pdf_cells", "metadata"],
    "tat_dqa": ["images", "texts"],
}

# Longest answers we train on, in words. Longer turns would not fit the
# sequence next to up to ten views of image tokens.
MAX_ANSWER_WORDS = 120
MAX_TABLE_CELLS = 60


# ---------------------------------------------------------------------------
# qa: Cauldron and FineVision question-answer rows
# ---------------------------------------------------------------------------


def qa_turns(raw: dict, group: str, rng: random.Random) -> list[list[str]]:
    """Every pair, shuffled: plotqa has ~90 per chart and the first ones share a template."""
    turns = s2.qa_turns(raw, group)
    rng.shuffle(turns)
    return turns


# ---------------------------------------------------------------------------
# TAT-DQA (FineVision copy): the human answer without FineVision's wrapper
# ---------------------------------------------------------------------------

# FineVision wraps each TAT-DQA answer in a template with a truncated quote
# of the evidence ("According to the financial document, $8.6 million. The
# relevant text states: \"...\""). We keep the answer and drop the wrapper.
TAT_DQA_LEADS = ("According to the financial document, ", "The document shows two values: ",
                 "The document shows: ",
                 "To answer this question, I need to perform calculations using the financial data. ")  # fmt: skip
TAT_DQA_TAILS = (" The relevant text states:", " From the document:", " The document states:",
                 " This is based on the information:", " The key data points involved are:",
                 " Locate and analyze")  # fmt: skip
TAT_DQA_QUESTION_LEADS = ("Also, ", "Additionally, ", "can you calculate: ")


def tat_dqa_answer(text: str) -> str:
    for tail in TAT_DQA_TAILS:
        text = text.split(tail)[0]
    for lead in TAT_DQA_LEADS:
        text = text.removeprefix(lead)
    return text.strip()


def tat_dqa_question(text: str) -> str:
    for lead in TAT_DQA_QUESTION_LEADS:
        text = text.removeprefix(lead)
    return text.strip()


def tat_dqa_turns(raw: dict, group: str) -> tuple[list, list]:
    turns = [
        [tat_dqa_question(t["user"]), tat_dqa_answer(t["assistant"]), group] for t in raw["texts"]
    ]
    return [t for t in turns if t[0] and t[1]], []


# ---------------------------------------------------------------------------
# Tables as Markdown (SynthChartNet OTSL, PubTabNet HTML)
# ---------------------------------------------------------------------------


def markdown_table(rows: list[list[str]]) -> str:
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def otsl_rows(otsl: str) -> list[list[str]] | None:
    """Cells of an OTSL table, or None if it has merged cells (lcel, ucel, xcel)."""
    body = re.sub(r"<loc_\d+>|</?chart>|<\w+_chart>", "", otsl)
    rows = []
    for line in body.split("<nl>"):
        cells = re.findall(r"<(fcel|ecel|ched|rhed|srow|lcel|ucel|xcel)>([^<]*)", line)
        if not cells:
            continue
        if any(tag in ("lcel", "ucel", "xcel") for tag, _ in cells):
            return None
        rows.append([text.strip() for _, text in cells])
    if len(rows) < 2 or len({len(r) for r in rows}) != 1:
        return None
    return rows


def synthchartnet_turns(raw: dict, group: str) -> tuple[list, list]:
    """Chart type and the chart's table. The table is what the chart was rendered from."""
    otsl = raw["texts"][0]["assistant"]
    turns = []
    kind = re.search(r"<(\w+?)_chart>", otsl)
    if kind:
        turns.append(
            ["What type of chart is this?", f"A {kind.group(1).replace('_', ' ')} chart.", group]
        )
    rows = otsl_rows(otsl)
    if rows and sum(len(r) for r in rows) <= MAX_TABLE_CELLS:
        turns.append(["Convert this chart to a table.", markdown_table(rows), group])
        return turns, []
    return turns, [["Convert this chart to a table.", otsl, group]]


# ---------------------------------------------------------------------------
# DocLayNet: read the page
# ---------------------------------------------------------------------------


def touching(left: dict, right: dict) -> bool:
    """Two cells on one line with no gap: the PDF split a word ("Motocr" + "oss", "7" + "1")."""
    lx, ly, lw, lh = left["bbox"]
    rx, ry, _rw, _rh = right["bbox"]
    same_line = abs(ry - ly) < 0.5 * lh
    return same_line and -0.1 * lh < rx - (lx + lw) < 0.25 * lh and not left["text"][-1:].isspace()


def cell_text(cells: list[dict]) -> str:
    """Join the PDF text cells of one layout box. A word split across cells is
    joined back: by a hyphen at a line end ("com-" + "plemented"), or by two
    touching cells on one line."""
    text, prev = "", None
    for cell in cells:
        part = " ".join(cell["text"].split())
        if not part:
            continue
        if prev is None:
            text = part
        elif text.endswith("-") and part[:1].islower():
            text = text[:-1] + part
        elif touching(prev, cell):
            text += part
        else:
            text += " " + part
        prev = cell
    return text


def glyph_px(cells: list[dict], page_side: float, lcfg: dict) -> float:
    """Glyph height of a box's text on the tile grid: 0.7 x the median cell height
    (a cell is one line of text), scaled from the page to `lcfg['side']`."""
    height = statistics.median(c["bbox"][3] for c in cells)
    return 0.7 * height / page_side * lcfg["side"]


def doclaynet_turns(raw: dict, group: str, lcfg: dict, rng: random.Random) -> tuple[list, list]:
    """Page type, then reading turns. Text and boxes are the human labels plus the PDF text."""
    meta = raw["metadata"]
    page_side = max(meta["coco_width"], meta["coco_height"])
    page_type = meta["doc_category"].replace("_", " ")
    layout = [["What kind of document page is this?", f"A page from {page_type}.", group]]

    boxes: dict[str, list[list[dict]]] = {}
    for category, cells in zip(raw["category_id"], raw["pdf_cells"], strict=True):
        if cells:
            boxes.setdefault(s2.DOCLAYNET_CLASSES[category], []).append(cells)

    reading = []
    for name, question in (
        ("title", "What is the title of this page?"),
        ("section header", "What is the section heading on this page?"),
        ("page header", "What does the page header say?"),
        ("page footer", "What does the page footer say?"),
        ("caption", "What does the caption say?"),
    ):
        if len(boxes.get(name, [])) == 1:  # exactly one, so the question has one answer
            reading.append((question, boxes[name][0]))
    paragraphs = [c for c in boxes.get("text", []) if 8 <= len(cell_text(c).split()) <= 80]
    for cells in rng.sample(paragraphs, min(2, len(paragraphs))):
        start = " ".join(cell_text(cells).split()[:4])
        reading.append((f'Read the paragraph that starts with "{start}".', cells))

    kept, deferred = [], []
    for question, cells in reading:
        answer = cell_text(cells)
        if not answer or len(answer.split()) > MAX_ANSWER_WORDS:
            continue
        legible = glyph_px(cells, page_side, lcfg) >= lcfg["min_text_px"]
        (kept if legible else deferred).append([question, answer, group])
    # A page with nothing legible to read is deferred whole: stage 2 already
    # trained its layout turns.
    return (layout + kept, deferred) if kept else ([], layout + deferred)


# ---------------------------------------------------------------------------
# PubTabNet: read the table
# ---------------------------------------------------------------------------


def pubtabnet_grid(html: dict) -> list[list[str]] | None:
    """Rows of cell text, or None if any cell spans rows or columns."""
    tokens, cells = html["structure"]["tokens"], html["cells"]
    rows, row, n = [], [], 0
    for i, tok in enumerate(tokens):
        if tok == "<tr>":
            row = []
        elif tok == "</tr>":
            rows.append(row)
        elif tok in ("<td>", "<td"):
            if tok == "<td" and "span" in "".join(tokens[i + 1 : i + 3]):
                return None
            text = re.sub(r"<[^>]+>", "", "".join(cells[n]["tokens"]))
            row.append(" ".join(text.split()))
            n += 1
    if len(rows) < 2 or len({len(r) for r in rows}) != 1:
        return None
    return rows


def pubtabnet_turns(raw: dict, group: str, lcfg: dict, rng: random.Random) -> tuple[list, list]:
    """Counts (as in stage 2), then headers, two cell lookups and the whole table."""
    counts, counts_deferred = s2.pubtabnet_turns(raw, group, lcfg)
    if counts_deferred:  # too many rows or columns to read on the tile grid
        return [], counts_deferred
    grid = pubtabnet_grid(ast.literal_eval(raw["html"]))
    if grid is None:
        return counts, []
    header, body = grid[0], grid[1:]
    turns = list(counts)
    if all(header):
        turns.append(["What are the column headers of this table?", " | ".join(header), group])
    labels = Counter(r[0] for r in body)
    lookups = [
        (r[0], header[c], r[c])
        for r in body
        for c in range(1, len(header))
        if r[0] and labels[r[0]] == 1 and header[c] and r[c]
    ]
    for label, column, value in rng.sample(lookups, min(2, len(lookups))):
        turns.append(
            [f'In the row "{label}", what is the value in the column "{column}"?', value, group]
        )
    if len(grid) * len(header) <= MAX_TABLE_CELLS:
        turns.append(["Transcribe this table as Markdown.", markdown_table(grid), group])
    return turns, []


# ---------------------------------------------------------------------------
# Dispatch and build
# ---------------------------------------------------------------------------


def eval_side_hashes(key: str, data: bytes, side: dict) -> dict:
    """sha256 and pHash of the original file after the eval images' normalization."""
    try:
        stored, _, _ = normalize_image(data, side["max_side"], side["jpeg_quality"])
    except Exception:  # noqa: BLE001 - undecodable; validate drops the row as corrupt
        return {"key": key, "eval_side_sha256": None, "eval_side_phash": None}
    phash = phash_hex(decode_image(stored))
    return {"key": key, "eval_side_sha256": sha256_hex(stored), "eval_side_phash": phash}


def turns_for(raw: dict, subset: dict, lcfg: dict, rng: random.Random) -> tuple[list, list]:
    kind, group = subset["kind"], subset["name"]
    if kind == "qa":
        rule = getattr(legibility, subset["legibility"])
        return rule(qa_turns(raw, group, rng), lcfg)
    if kind == "tat_dqa":
        return tat_dqa_turns(raw, group)
    if kind == "synthchartnet":
        return synthchartnet_turns(raw, group)
    if kind == "synthcodenet":
        return s2.synthcodenet_turns(raw, group, lcfg)
    if kind == "doclaynet":
        return doclaynet_turns(raw, group, lcfg, rng)
    if kind == "pubtabnet":
        return pubtabnet_turns(raw, group, lcfg, rng)
    raise ValueError(f"unknown kind {kind}")


def pick_rows(n_total: int, subset: dict, seed: int) -> set[int]:
    """Row indices to read: `rows` of them (all when null), never one of `avoid_rows`."""
    candidates = range(n_total)
    if subset.get("avoid_rows"):
        avoid = subset["avoid_rows"]
        stage2 = set(random.Random(avoid["seed"]).sample(range(n_total), avoid["rows"]))
        candidates = [i for i in range(n_total) if i not in stage2]
    wanted = subset.get("rows")
    if wanted is None or wanted >= len(candidates):
        return set(candidates)
    return set(random.Random(seed).sample(candidates, wanted))


def build(subset: dict, paths: list[str], cfg: dict) -> dict:
    """Read one source, keep rows with at least one legible turn, write shards and catalogs."""
    start = time.time()
    ccfg = cfg["catalog"]
    # A source may set its own legibility values (v0.3: DocLayNet pages are
    # stored at their native 1025 px, so its reference side is 1024, not 672).
    lcfg = cfg["legibility"] | subset.get("legibility_overrides", {})
    out_dir, shards_dir = ccfg["build_dir"], ccfg["build_shards_dir"]
    name, kind = subset["name"], subset["kind"]
    n_total = s2.total_rows(paths)
    picked = pick_rows(n_total, subset, cfg["seed"])

    rows, deferred_rows, records, shard_paths, eval_side = [], [], [], [], []
    counts = Counter()
    sizes = Counter()  # stored long side, to check the headroom claim in the config

    def flush():
        path = f"{shards_dir}/{name}/{len(shard_paths):05d}.parquet"
        write_shard(records, Path(path))
        for row in rows[len(rows) - len(records) :]:  # the rows of these records
            row["image_shard"] = path
        shard_paths.append(path)
        records.clear()

    for index, raw in s2.iter_rows(paths, COLUMNS[kind]):
        if index not in picked:
            continue
        data = s2.image_bytes(raw, kind)
        if data is None:
            counts["skipped_not_one_image"] += 1
            continue
        # One generator per row, so a row's turns do not depend on which rows came before.
        rng = random.Random(f"{cfg['seed']}/{name}/{index}")
        kept, deferred = turns_for(raw, subset, lcfg, rng)
        long = [t for t in kept if len(t[1].split()) > MAX_ANSWER_WORDS]
        kept = [t for t in kept if t not in long][: ccfg["max_qa_turns"]]
        deferred += long
        counts["turns_too_long"] += len(long)
        counts["turns_kept"] += len(kept)
        counts["turns_deferred"] += len(deferred)
        key = f"{name}/{index:07d}"
        if deferred:
            deferred_row = s2.base_row(key, subset, index, cfg) | {"qa": json.dumps(deferred)}
            deferred_rows.append(deferred_row)
        if not kept:
            counts["rows_deferred"] += 1
            continue
        counts["rows_kept"] += 1
        record = shard_record(
            key, data, ccfg["max_side"], ccfg["jpeg_quality"], ccfg.get("max_pixels")
        )
        long_side = max(record["orig_width"] or 0, record["orig_height"] or 0)
        area = (record["orig_width"] or 0) * (record["orig_height"] or 0)
        shrunk = long_side > ccfg["max_side"] or area > (ccfg.get("max_pixels") or area)
        sizes["original_long_side_over_max_side" if shrunk else "kept_native"] += 1
        records.append(record)
        eval_side.append(eval_side_hashes(key, data, ccfg["eval_side"]))
        rows.append(s2.base_row(key, subset, index, cfg) | {"qa": json.dumps(kept)})
        if len(records) == ccfg["shard_size"]:
            flush()
    if records:
        flush()
    write_catalog(rows, f"{out_dir}/{name}.parquet")
    write_catalog(deferred_rows, f"{out_dir}/deferred/{name}.parquet")
    Path(f"{out_dir}/eval_side").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(eval_side), f"{out_dir}/eval_side/{name}.parquet")
    return {
        "source": name,
        "kind": kind,
        "rows_in_source": n_total,
        "rows_sampled": len(picked),
        **dict(counts),
        **dict(sizes),
        "shards": len(shard_paths),
        "seconds": round(time.time() - start, 1),
    }
