"""v0.3.2 photo text: legibility in the tiles, reading order, turns, val exclusion.

Tiny synthetic inputs only; no network (fetch is a stub).
"""

import json
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from pipeline import decontaminate, legibility
from pipeline import photo_text as pt
from pipeline.common import encode_jpeg, load_config, normalize_image, sha256_hex

TCFG = {"tile_size": 512, "max_tiles": 9, "slack": 0.2}
LCFG = {"min_text_px": 8, "stage2_side": 224}


def cfg(tmp_path=None, seq_len=2048):
    out = {
        "seed": 0,
        "legibility": LCFG,
        "photo_text": {
            "source": "s3c_photo_text",
            "license": "CC BY 4.0; CC BY 2.0",
            "max_region_turns": 2,
            "max_region_words": 20,
            "aspect_tolerance": 0.02,
            "fetch_workers": 2,
            "fit": {
                "seq_len": seq_len,
                "image_tokens": 64,
                "image_token_id": -200,
                "tiling": TCFG,
                "caption_prompts": ["Describe this photo."],
            },
        },
        "validate": {"min_words": 3, "max_words": 150, "min_ascii_ratio": 0.95},
    }
    if tmp_path is not None:
        out["catalog"] = {"max_side": 1536, "max_pixels": 2359296, "jpeg_quality": 90,
                          "eval_side": {"max_side": 512, "jpeg_quality": 90},
                          "build_dir": str(tmp_path / "catalog"),
                          "build_shards_dir": str(tmp_path / "shards")}  # fmt: skip
    return out


class CharTokenizer:
    """One token per character: enough to test length cuts without a download."""

    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def word(text, x, y, w=40, h=20):
    return pt.Word(text, x, y, w, h)


# ---------------------------------------------------------------------------
# Legibility in the tiles
# ---------------------------------------------------------------------------


def test_tile_text_px_uses_the_grid_rows():
    # 1024 x 768 -> 2 x 2 tiles of 512: the photo is shown 1024 px tall.
    assert legibility.tile_text_px(6, 1024, 768, TCFG) == 6 * 1024 / 768
    # The stage-2 square shows the same box at 1.75 px.
    assert legibility.text_px(6, 768, {"side": 224}) == 1.75
    # A 1024 x 468 strip gets 1 x 2 tiles: 512 px tall.
    assert legibility.tile_text_px(10, 1024, 468, TCFG) == 10 * 512 / 468


def test_textvqa_small_answer_kept_in_tiles_but_not_at_224():
    words = [word("Joe's", 100, 100, 50, 7), word("Diner", 160, 100, 50, 7)]
    size = (1024, 768)
    questions = [["what is the diner called?", "joe's diner"],
                 ["is it open?", "yes"]]  # fmt: skip
    kept, deferred = pt.textvqa_turns(questions, words, size, LCFG, TCFG)
    assert kept == [["what is the diner called?", "joe's diner", "textvqa"]]
    assert deferred == [["is it open?", "yes", "textvqa"]]  # "yes" is not in the OCR words
    assert pt.kept_at_224(questions, words, 768, LCFG | {"side": 224}) == 0


def test_answer_match_ignores_punctuation_and_takes_smallest_box():
    words = [word("STOP.", 0, 0, 40, 30), word("stop", 0, 100, 20, 5)]
    assert pt.answer_box_height("stop", words) == 5
    assert pt.answer_box_height("go", words) is None
    assert pt.answer_box_height("...", words) is None


# ---------------------------------------------------------------------------
# Reading order
# ---------------------------------------------------------------------------


def test_reading_lines_rows_top_to_bottom_words_left_to_right():
    words = [
        word("line", 200, 62), word("Second", 10, 60), word("World", 120, 12),
        word("here", 300, 58), word("Hello", 10, 10),
    ]  # fmt: skip
    random.Random(0).shuffle(words)
    assert pt.reading_lines(words) == ["Hello World", "Second line here"]


def test_reading_lines_starts_a_line_below_the_first_words_box():
    words = [word("a", 0, 0, 10, 10), word("b", 50, 11, 10, 10)]  # centre 16 > 0 + 10
    assert pt.reading_lines(words) == ["a", "b"]


def test_read_turn_cuts_to_first_lines_when_too_long():
    lines = ["first line", "second line", "third line"]
    grid = (1, 1)  # 64 placeholders
    fit = cfg(seq_len=64 + 80)["photo_text"]["fit"]
    turn = pt.read_turn(lines, grid, CharTokenizer(), fit, None)
    assert turn[0] == "Read the first 1 lines of text in this image."
    assert turn[1] == "first line"
    whole = pt.read_turn(lines, grid, CharTokenizer(), cfg()["photo_text"]["fit"], None)
    assert whole == [pt.READ_PROMPT, "first line\nsecond line\nthird line", "textocr_read"]


# ---------------------------------------------------------------------------
# Region turns and the whole image
# ---------------------------------------------------------------------------


def test_region_turn_only_when_the_ninth_is_exactly_its_words():
    c = cfg()["photo_text"]
    size = (900, 900)  # ninths of 300 px
    rng = random.Random(0)
    alone = [word("EXIT", 20, 20, 80, 30)]
    assert pt.region_turns(alone, size, LCFG, TCFG, c, rng) == [
        ["What does the text in the top-left part of the image say?", "EXIT", "textocr_region"]
    ]
    straddling = alone + [word("SALE", 280, 40, 60, 30)]  # crosses into top-middle
    assert pt.region_turns(straddling, size, LCFG, TCFG, c, rng) == []
    unreadable = alone + [word(".", 150, 150, 30, 30)]
    assert pt.region_turns(unreadable, size, LCFG, TCFG, c, rng) == []
    tiny = alone + [word("ok", 150, 150, 10, 3)]  # 3 px -> 3.4 px in the tiles
    assert pt.region_turns(tiny, size, LCFG, TCFG, c, rng) == []


def record(words, questions=(), caption=None, size=(1024, 768)):
    return {"image_id": "00aa", "ann_width": size[0], "ann_height": size[1],
            "words": json.dumps([[w.text, w.x, w.y, w.w, w.h] for w in words]),
            "questions": json.dumps(list(questions)), "caption": caption}  # fmt: skip


def test_image_turns_skip_illegible_marks_but_not_small_words():
    words = [word("OPEN", 100, 100, 80, 30), word(".", 400, 400, 30, 30)]
    kept, _, counts = pt.image_turns(record(words), (1024, 768), cfg(), CharTokenizer())
    assert [pt.READ_PROMPT, "OPEN", "textocr_read"] in kept
    small = words + [word("tiny", 600, 600, 20, 4)]  # 5.3 px in the tiles
    kept, _, counts = pt.image_turns(record(small), (1024, 768), cfg(), CharTokenizer())
    assert not any(t[2] == "textocr_read" for t in kept)
    assert counts["read_blocked_by_small_word"] == 1


def test_image_turns_scale_boxes_to_the_stored_size_and_check_shape():
    words = [word("OPEN", 200, 200, 160, 60)]
    rec = record(words, size=(2048, 1536))  # annotated on a 2x copy
    kept, _, _ = pt.image_turns(rec, (1024, 768), cfg(), CharTokenizer())
    assert [pt.READ_PROMPT, "OPEN", "textocr_read"] in kept
    kept, _, counts = pt.image_turns(rec, (768, 1024), cfg(), CharTokenizer())  # rotated
    assert counts["aspect_mismatch"] == 1 and kept == []


# ---------------------------------------------------------------------------
# Plan, build and decontamination
# ---------------------------------------------------------------------------


def write_json(path, data):
    path.write_text(json.dumps(data))
    return str(path)


def info_row(image_id):
    return {"ImageID": image_id, "OriginalURL": f"https://farm.staticflickr.com/1/{image_id[-3:]}1_o.jpg",
            "OriginalLandingURL": "https://flickr.com/x", "License": "https://cc/by/2.0",
            "Author": "someone"}  # fmt: skip


def test_plan_leaves_out_textvqa_val_images(tmp_path):
    c = cfg()
    q = lambda image_id: {"image_id": image_id, "question": "what?", "answers": ["exit"] * 10}
    c["photo_text"] |= {
        "textvqa_train": write_json(tmp_path / "tr.json", {"data": [q("a1"), q("v1")]}),
        "textvqa_val": write_json(tmp_path / "va.json", {"data": [q("v1")]}),
        "textocr_train": write_json(tmp_path / "ocr.json", {
            "imgs": {"a1": {"width": 1024, "height": 768}},
            "anns": {"a1_1": {"image_id": "a1", "utf8_string": "EXIT", "bbox": [0, 0, 80, 7]}}}),
        "textcaps_train": write_json(tmp_path / "tc.json", {"data": [
            {"image_id": "a1", "caption_str": "An exit sign above a door."}]}),
    }  # fmt: skip
    records, counts = pt.plan_rows(c, {i: info_row(i) for i in ("a1", "v1")})
    assert [r["image_id"] for r in records] == ["a1"]
    assert counts["images_dropped_textvqa_val"] == 1
    assert counts["questions_kept_tiles"] == 1 and counts["questions_kept_224"] == 0
    assert pt.val_overlap([{"id": "s3c_photo_text/a1"}], {"v1"}) == []
    assert pt.val_overlap([{"id": "s3c_photo_text/v1"}], {"v1"}) == ["s3c_photo_text/v1"]


def test_build_records_and_decontaminate_match_an_eval_photo(tmp_path):
    pixels = np.random.default_rng(0).integers(0, 255, (768, 1024, 3), dtype=np.uint8)
    original = encode_jpeg(Image.fromarray(pixels), 95)  # the bucket's file
    words = [word("EXIT", 100, 100, 80, 30)]
    rec = record(words, [["what does the sign say?", "exit"]], "An exit sign above a door.")
    rec |= {"license_url": "l", "url": "u", "author": "a", "flickr_id": "123", "fetch_url": "f"}
    out = pt.build_records([rec], cfg(tmp_path), CharTokenizer(), fetch=lambda url: original)
    [row] = out["rows"]
    assert row["id"] == "s3c_photo_text/00aa" and row["text"] == "An exit sign above a door."
    groups = [t[2] for t in json.loads(row["qa"])]
    assert groups == ["textvqa", "textocr_region", "textocr_read"]
    assert out["counts"]["stored_as_served"] == 1

    # The eval set fetched the same file: orig_sha256 matches, and the eval-side
    # hash matches the eval image's own sha256 (512 px, JPEG 90).
    full = row | {k: out["shard"][0][k] for k in ("sha256", "phash", "orig_sha256")}
    full |= out["eval_side"][0]
    dcfg = {"decontaminate": {"phash_skip_sources": [], "phash_max_distance": 4}}
    empty = {"phash": np.array([], dtype=np.uint64), "phash_ids": [], "scene_keys": {}}
    by_orig = empty | {"sha256": {sha256_hex(original): "textvqa_val/00aa"}}
    assert decontaminate.image_match(full, by_orig, dcfg) == ("eval_sha256", "textvqa_val/00aa")
    eval_sha = sha256_hex(normalize_image(original, 512, 90)[0])
    by_eval = empty | {"sha256": {eval_sha: "textvqa_val/00aa"}}
    assert decontaminate.image_match(full, by_eval, dcfg) == ("eval_sha256", "textvqa_val/00aa")
    by_flickr = empty | {"sha256": {}, "flickr_ids": {"123": "textvqa_val/00aa"}}
    assert decontaminate.image_match(full, by_flickr, dcfg)[0] == "eval_flickr_id"


def test_build_chunk_writes_parts_that_ingest_reads(tmp_path, monkeypatch):
    pixels = np.zeros((600, 800, 3), dtype=np.uint8)
    original = encode_jpeg(Image.fromarray(pixels), 95)
    monkeypatch.setattr(pt, "download", lambda url: original)
    c = cfg(tmp_path)
    c["photo_text"]["chunk_images"] = 10
    rec = record([word("EXIT", 100, 100, 80, 30)], size=(800, 600))
    rec |= {"license_url": "l", "url": "u", "author": "a", "flickr_id": None, "fetch_url": "f"}
    path = tmp_path / "catalog" / "plan.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([rec]), path)
    assert pt.chunk_count(c) == 1
    stats = pt.build_chunk(c, 0, CharTokenizer())
    assert stats["rows_kept"] == 1
    part = pq.read_table(tmp_path / "catalog" / "parts" / "s3c_photo_text_0000.parquet").to_pylist()
    assert part[0]["image_shard"].endswith("s3c_photo_text/0000.parquet")
    side = pq.read_table(tmp_path / "catalog" / "eval_side" / "s3c_photo_text_0000.parquet")
    assert side.column("key").to_pylist() == ["s3c_photo_text/00aa"]


def test_config_fit_matches_the_v032_pack_and_the_source_is_tiled():
    photo = load_config("configs/pipeline_v032_photo_text.yaml")["photo_text"]
    pack = load_config("configs/track_b_v032_stage3c.yaml")["pack"]
    fit = photo["fit"]
    assert fit["seq_len"] == pack["seq_len"] and fit["image_tokens"] == pack["image_tokens"]
    assert {k: pack["tiling"][k] for k in fit["tiling"]} == fit["tiling"]
    assert photo["source"] in pack["tiling"]["sources"]
    merge_pack = load_config("configs/pipeline_v032_stage3c.yaml")["pack"]
    assert photo["source"] in merge_pack["tiling"]["sources"]
    assert fit["caption_prompts"] == merge_pack["caption_prompts"]
