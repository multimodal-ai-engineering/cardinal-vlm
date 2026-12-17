"""Stage-3 builders: reading turns, legibility on the tile grid, eval-side hashes."""

import json
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from pipeline import decontaminate
from pipeline import stage3_builders as s3
from pipeline.common import encode_png, normalize_image, sha256_hex

LCFG = {"side": 672, "min_text_px": 6, "min_glyph_width_px": 4, "min_row_px": 12,
        "max_columns": 20, "max_count": 20}  # fmt: skip


def cell(x, y, w, h, text):
    return {"bbox": [x, y, w, h], "text": text, "font": {"color": [0], "name": "f", "size": 1.0}}


def test_cell_text_joins_split_words():
    cells = [
        cell(0, 0, 50, 15, "Motocr"),
        cell(50, 0, 30, 15, "oss "),
        cell(85, 0, 40, 15, "Mania"),
    ]
    assert s3.cell_text(cells) == "Motocross Mania"
    cells = [cell(0, 0, 90, 15, "com-"), cell(0, 15, 90, 15, "plemented by")]
    assert s3.cell_text(cells) == "complemented by"


def doclaynet_row(cell_height):
    title = [cell(100, 50, 300, cell_height, "Annual Report 2004")]
    words = [
        "the",
        "company",
        "reported",
        "higher",
        "revenue",
        "and",
        "lower",
        "costs",
        "in",
        "the",
        "year",
    ]
    para = [cell(100, 200, 600, cell_height, " ".join(words))]
    return {
        "category_id": [11, 10],
        "pdf_cells": [title, para],
        "bboxes": [[100, 50, 300, 20], [100, 200, 600, 20]],
        "metadata": {"coco_width": 1025, "coco_height": 1025, "doc_category": "financial_reports"},
    }


def test_doclaynet_reading_and_legibility():
    kept, deferred = s3.doclaynet_turns(doclaynet_row(15), "doclaynet", LCFG, random.Random(0))
    questions = [q for q, _, _ in kept]
    assert "What is the title of this page?" in questions
    assert any(q.startswith("Read the paragraph") for q in questions)
    assert not deferred
    # 8 px cells: 0.7 * 8 / 1025 * 672 = 3.7 px glyphs, too small; the page is deferred
    kept, deferred = s3.doclaynet_turns(doclaynet_row(8), "doclaynet", LCFG, random.Random(0))
    assert kept == [] and len(deferred) == 3


def test_pubtabnet_grid_and_markdown():
    tokens = ["<thead>", "<tr>", "<td>", "</td>", "<td>", "</td>", "</tr>", "</thead>",
              "<tbody>", "<tr>", "<td>", "</td>", "<td>", "</td>", "</tr>", "</tbody>"]  # fmt: skip
    cells = [{"tokens": list(t)} for t in ("Name", "Value", "alpha", "1.5")]
    html = {"structure": {"tokens": tokens}, "cells": cells}
    assert s3.pubtabnet_grid(html) == [["Name", "Value"], ["alpha", "1.5"]]
    kept, _ = s3.pubtabnet_turns({"html": repr(html)}, "pubtabnet", LCFG, random.Random(0))
    answers = {q: a for q, a, _ in kept}
    assert answers['In the row "alpha", what is the value in the column "Value"?'] == "1.5"
    assert answers["Transcribe this table as Markdown."].startswith("| Name | Value |")


def test_otsl_rows_rejects_merged_cells():
    otsl = "<chart><bar_chart><fcel>A<fcel>B<nl><fcel>1<fcel>2<nl></chart>"
    assert s3.otsl_rows(otsl) == [["A", "B"], ["1", "2"]]
    assert s3.otsl_rows("<fcel>A<lcel><nl><fcel>1<fcel>2<nl>") is None


def test_build_writes_eval_side_hashes_that_decontaminate_matches(tmp_path):
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 255, (900, 1600, 3), dtype=np.uint8)  # larger than 672
    original = encode_png(Image.fromarray(pixels))
    tokens = ["<tr>", "<td>", "</td>", "<td>", "</td>", "</tr>",
              "<tr>", "<td>", "</td>", "<td>", "</td>", "</tr>"]  # fmt: skip
    html = {"structure": {"tokens": tokens},
            "cells": [{"tokens": list(t)} for t in ("Name", "Value", "alpha", "1.5")]}  # fmt: skip
    path = tmp_path / "src.parquet"
    pq.write_table(
        pa.table({"image": [{"bytes": original, "path": None}], "html": [repr(html)]}), path
    )

    cfg = {
        "seed": 0,
        "legibility": LCFG,
        "catalog": {
            "max_side": 672,
            "jpeg_quality": 90,
            "shard_size": 10,
            "max_qa_turns": 8,
            "eval_side": {"max_side": 512, "jpeg_quality": 90},
            "build_dir": str(tmp_path / "catalog"),
            "build_shards_dir": str(tmp_path / "shards"),
        },
    }
    subset = {"name": "pubtabnet", "kind": "pubtabnet", "rows": None, "license": "x",
              "repo": "r", "revision": "v"}  # fmt: skip
    stats = s3.build(subset, [str(path)], cfg)
    assert stats["rows_kept"] == 1 and stats["original_long_side_over_max_side"] == 1

    # The eval set holds the same picture normalized at 512 px: exact sha256 match.
    eval_sha = sha256_hex(normalize_image(original, 512, 90)[0])
    row = {"id": "pubtabnet/0000000", "source": "pubtabnet", "sha256": "stored-672",
           "phash": "0" * 16}  # fmt: skip
    dcfg = {"decontaminate": {"eval_side_hashes": str(tmp_path / "catalog" / "eval_side"),
                              "phash_skip_sources": [], "phash_max_distance": 4}}  # fmt: skip
    assert decontaminate.add_eval_side_facts([row], dcfg) == 1
    manifest = {"sha256": {eval_sha: "chartqa/1"}, "phash": np.array([], dtype=np.uint64),
                "phash_ids": [], "scene_keys": {}}  # fmt: skip
    assert decontaminate.image_match(row, manifest, dcfg) == ("eval_sha256", "chartqa/1")
    catalog = pq.read_table(tmp_path / "catalog" / "pubtabnet.parquet").to_pylist()
    assert json.loads(catalog[0]["qa"])[0][0] == "How many rows does this table have?"
