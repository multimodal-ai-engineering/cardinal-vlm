"""v0.3.2 photo text: TextVQA / TextOCR photos re-read at the 512 px tile budget.

The broadened stage 2 (stage2_photos.py) kept a TextVQA question only if its
answer words were at least `min_text_px` tall in one 224 px square, and
stored the photos at 512 px. The v0.3 model reads up to 9 tiles of 512 px
plus a global view (model/tiling.py:choose_grid_budget), so it can see text
that was illegible then, but it never trained on it. v0.3 did the same
re-read for documents (configs/pipeline_v03_docs.yaml); this module does it
for photos with text. Source name `s3c_photo_text`.

Images: every Open Images train image in TextVQA train or TextOCR train, as
served by the Open Images bucket (catalog.OPEN_IMAGES_BUCKET, 1024 px long
side), stored up to the tile budget (catalog.max_side, max_pixels), so in
practice at the size served. TextVQA val images are Open Images train images
too (docs/research/stage2_sources.md section 7a): they are left out here by
ImageID, and the decontaminate stage drops them again by sha256, Flickr id
and pHash. TextOCR val is never read.

Turns per image, one group each (pack.py makes each group its own
conversations; the caption opens the first):

| group          | turns                                                         |
| -------------- | ------------------------------------------------------------- |
| textvqa        | every TextVQA train question whose answer words are legible   |
|                | in the tiles (most common of the ten answers, as stage 2)     |
| textocr_region | up to `max_region_turns`: "What does the text in the top-left |
|                | part of the image say?" for a ninth of the image whose words  |
|                | are all inside it and all legible                             |
| textocr_read   | "Read all the text in this image.": the TextOCR words in      |
|                | reading order, when every readable word is legible            |
| (caption)      | the first TextCaps caption (human, CC BY 4.0)                 |

Legibility (legibility.tile_text_px): a word's box height, measured in the
tiles the model reads for this image's grid, must be at least `min_text_px`
(8, as stage 2). Stage 2 measured the same box against one 224 px square.
A TextVQA question whose answer is not among the image's OCR words is
deferred, as in stage 2: its text height is unknown.

TextOCR marks words nobody could read with ".". They are left out of every
answer; a person cannot read them either. A word that is readable but too
small for the tiles blocks the read and region turns of its image, so an
answer never leaves out text the annotators read.

Run on Modal by scripts/modal_pipeline.py (step build_v032_photo_text): one
container writes the plan (`plan_rows`, annotations only), then one container
per chunk downloads its images and builds the rows (`build_chunk`).
"""

import json
import random
import re
import time
from collections import Counter, namedtuple
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from model.tiling import grid_for
from pipeline import catalog, legibility, pack, stage2_photos, validate
from pipeline.fetch import download, shard_record, write_shard
from pipeline.stage3_builders import eval_side_hashes

# One TextOCR word, its box in pixels of the image it is measured on.
Word = namedtuple("Word", "text x y w h")

ILLEGIBLE = {"", "."}  # TextOCR's mark for a word the annotators could not read

READ_PROMPT = "Read all the text in this image."
READ_FIRST_PROMPT = "Read the first {n} lines of text in this image."
REGION_PROMPT = "What does the text in the {name} part of the image say?"

# The image cut into thirds each way, row by row: (name, row, column).
REGIONS = [
    ("top-left", 0, 0), ("top-middle", 0, 1), ("top-right", 0, 2),
    ("middle-left", 1, 0), ("center", 1, 1), ("middle-right", 1, 2),
    ("bottom-left", 2, 0), ("bottom-middle", 2, 1), ("bottom-right", 2, 2),
]  # fmt: skip


# ---------------------------------------------------------------------------
# 1. Annotations
# ---------------------------------------------------------------------------


def textvqa_questions(path: str) -> dict[str, list[list[str]]]:
    """ImageID -> [[question, most common answer], ...] in file order (as stage 2)."""
    with open(path) as f:
        data = json.load(f)["data"]
    out: dict[str, list[list[str]]] = {}
    for q in data:
        top = Counter(q["answers"]).most_common(1)[0][0]
        out.setdefault(q["image_id"], []).append([q["question"], top])
    return out


def textvqa_image_ids(path: str) -> set[str]:
    with open(path) as f:
        return {q["image_id"] for q in json.load(f)["data"]}


def textocr_words(path: str) -> tuple[dict, dict]:
    """TextOCR train: ImageID -> (width, height), and ImageID -> [[text, x, y, w, h], ...]."""
    with open(path) as f:
        data = json.load(f)
    sizes = {i: (im["width"], im["height"]) for i, im in data["imgs"].items()}
    words: dict[str, list] = {}
    for ann in data["anns"].values():
        words.setdefault(ann["image_id"], []).append([ann["utf8_string"], *ann["bbox"]])
    return sizes, words


def textcaps_captions(path: str) -> dict[str, str]:
    """ImageID -> its first TextCaps caption (as stage 1)."""
    with open(path) as f:
        data = json.load(f)["data"]
    first: dict[str, str] = {}
    for entry in data:
        first.setdefault(entry["image_id"], entry["caption_str"].strip())
    return first


# ---------------------------------------------------------------------------
# 2. Legibility in the tiles
# ---------------------------------------------------------------------------


def scale_words(raw: list, ann_size: tuple, size: tuple) -> list[Word]:
    """Words measured on the annotated image, moved to the stored image's pixels."""
    sx, sy = size[0] / ann_size[0], size[1] / ann_size[1]
    return [Word(t, x * sx, y * sy, w * sx, h * sy) for t, x, y, w, h in raw]


def readable(words: list[Word]) -> list[Word]:
    return [w for w in words if w.text not in ILLEGIBLE]


def is_legible(box_height: float, size: tuple, lcfg: dict, tcfg: dict) -> bool:
    return legibility.tile_text_px(box_height, size[0], size[1], tcfg) >= lcfg["min_text_px"]


def match_form(text: str) -> str:
    """Lowercase letters and digits only, so "STOP." matches the answer "stop"."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def answer_box_height(answer: str, words: list[Word]) -> float | None:
    """Height of the smallest OCR box holding an answer word, or None when some
    answer word is not an OCR word. Stage 2 compared lowercase strings; here
    punctuation is ignored too, which finds 2,238 more train answers."""
    tokens = {t for t in (match_form(a) for a in answer.split()) if t}
    boxes = [w.h for w in words if match_form(w.text) in tokens]
    if not tokens or not tokens <= {match_form(w.text) for w in words}:
        return None
    return min(boxes)


def textvqa_turns(questions, words, size, lcfg, tcfg) -> tuple[list, list]:
    """Keep a question if every answer word is an OCR word legible in the tiles."""
    kept, deferred = [], []
    for q, a in questions:
        h = answer_box_height(a, words)
        tall = h is not None and is_legible(h, size, lcfg, tcfg)
        (kept if tall else deferred).append([q, a, "textvqa"])
    return kept, deferred


def kept_at_224(questions: list, words: list[Word], height: float, lcfg: dict) -> int:
    """Questions the stage-2 rule kept (stage2_photos.textvqa_turns, unchanged),
    for the comparison count only."""
    old = [(w.text.lower(), w.h) for w in readable(words)]
    kept, _ = stage2_photos.textvqa_turns(questions, height, old, lcfg)
    return len(kept)


# ---------------------------------------------------------------------------
# 3. Reading order, read and region turns
# ---------------------------------------------------------------------------


def reading_lines(words: list[Word]) -> list[str]:
    """Words in reading order: lines top to bottom, words left to right.

    Words are taken by the height of their centre. A word joins the current
    line when its centre lies within the vertical extent of the line's first
    word; otherwise it starts a new line. Exact for level text; tilted text
    may split into more lines, which still reads top to bottom.
    """
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.y + w.h / 2, w.x)):
        centre = word.y + word.h / 2
        first = lines[-1][0] if lines else None
        if first is not None and first.y <= centre <= first.y + first.h:
            lines[-1].append(word)
        else:
            lines.append([word])
    return [" ".join(w.text for w in sorted(line, key=lambda w: w.x)) for line in lines]


def sample_length(turns: list, grid: tuple, tokenizer, fit: dict) -> int:
    """Tokens of one packed sample: the same function pack.py uses."""
    ids, _ = pack.tokenize_sample([(q, a) for q, a, *_ in turns], tokenizer, fit, grid)
    return len(ids)


def read_turn(lines: list[str], grid, tokenizer, fit: dict, opener: list | None) -> list | None:
    """All lines if the sample fits `seq_len`, else the first N lines.

    `opener` is the caption turn when the image has a caption: pack.py puts
    it in front of the first conversation, which may be this one, so the
    length always counts it.
    """
    before = [opener] if opener else []
    for n in range(len(lines), 0, -1):
        question = READ_PROMPT if n == len(lines) else READ_FIRST_PROMPT.format(n=n)
        turn = [question, "\n".join(lines[:n]), "textocr_read"]
        if sample_length(before + [turn], grid, tokenizer, fit) <= fit["seq_len"]:
            return turn
    return None


def inside(word: Word, box: tuple) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= word.x and word.x + word.w <= x1 and y0 <= word.y and word.y + word.h <= y1


def overlaps(word: Word, box: tuple) -> bool:
    x0, y0, x1, y1 = box
    return word.x < x1 and x0 < word.x + word.w and word.y < y1 and y0 < word.y + word.h


def region_turns(words: list[Word], size, lcfg, tcfg, pcfg, rng: random.Random) -> list:
    """Questions about the text in one ninth of the image.

    A ninth qualifies when every word touching it (readable or not) lies fully
    inside it, every one is readable and legible, and there are at most
    `max_region_words`. The answer is then exactly the text in that ninth.
    """
    width, height = size
    candidates = []
    for name, r, c in REGIONS:
        box = (c * width / 3, r * height / 3, (c + 1) * width / 3, (r + 1) * height / 3)
        touching = [w for w in words if overlaps(w, box)]
        if not touching or len(touching) > pcfg["max_region_words"]:
            continue
        if not all(inside(w, box) and w.text not in ILLEGIBLE for w in touching):
            continue
        if not all(is_legible(w.h, size, lcfg, tcfg) for w in touching):
            continue
        answer = " ".join(reading_lines(touching))
        candidates.append([REGION_PROMPT.format(name=name), answer, "textocr_region"])
    return rng.sample(candidates, min(len(candidates), pcfg["max_region_turns"]))


def same_shape(size: tuple, ann: tuple, tolerance: float) -> bool:
    """Width / height of the two sizes differ by at most `tolerance` (relative)."""
    return abs(size[0] / size[1] - ann[0] / ann[1]) <= tolerance * ann[0] / ann[1]


def image_turns(rec: dict, size: tuple, cfg: dict, tokenizer) -> tuple[list, list, Counter]:
    """(kept turns, deferred turns, counts) for one image stored at `size`."""
    pcfg, lcfg = cfg["photo_text"], cfg["legibility"]
    fit = pcfg["fit"]
    tcfg = fit["tiling"]
    counts = Counter()
    questions = json.loads(rec["questions"])
    raw = json.loads(rec["words"])
    ann = (rec["ann_width"], rec["ann_height"])
    # Boxes are in the annotated image's pixels. If the stored image has
    # another shape (a rotated copy), the boxes do not fit it: no OCR turns.
    if raw and not same_shape(size, ann, pcfg["aspect_tolerance"]):
        counts["aspect_mismatch"] += 1
        raw = []
    words = scale_words(raw, ann, size)
    kept, deferred = textvqa_turns(questions, words, size, lcfg, tcfg)
    rng = random.Random(f"{cfg['seed']}/{pcfg['source']}/{rec['image_id']}")
    kept += region_turns(words, size, lcfg, tcfg, pcfg, rng)
    text = readable(words)
    if text and all(is_legible(w.h, size, lcfg, tcfg) for w in text):
        grid = grid_for(size[0], size[1], tcfg)
        opener = [longest(fit["caption_prompts"]), rec["caption"]] if rec["caption"] else None
        lines = reading_lines(text)
        turn = read_turn(lines, grid, tokenizer, fit, opener)
        if turn:
            kept.append(turn)
            counts["read_turns"] += 1
            counts["read_turns_cut"] += turn[0] != READ_PROMPT
    elif text:
        counts["read_blocked_by_small_word"] += 1
    counts["turns_textvqa"] += sum(t[2] == "textvqa" for t in kept)
    counts["turns_region"] += sum(t[2] == "textocr_region" for t in kept)
    return kept, deferred, counts


def longest(prompts: list[str]) -> str:
    return max(prompts, key=len)


# ---------------------------------------------------------------------------
# 4. Plan (annotations only) and build (one chunk of images)
# ---------------------------------------------------------------------------


def plan_rows(cfg: dict, info: dict) -> tuple[list[dict], Counter]:
    """One plan record per image, sorted by ImageID, and the question counts
    under the stage-2 rule (224 px square) and the tile rule.

    The counts use the annotated image size; build_chunk recomputes every turn
    on the stored image.
    """
    pcfg, lcfg = cfg["photo_text"], cfg["legibility"]
    tcfg = pcfg["fit"]["tiling"]
    questions = textvqa_questions(pcfg["textvqa_train"])
    val_ids = textvqa_image_ids(pcfg["textvqa_val"])
    sizes, words = textocr_words(pcfg["textocr_train"])
    captions = textcaps_captions(pcfg["textcaps_train"])
    old_lcfg = lcfg | {"side": lcfg["stage2_side"]}
    records, counts = [], Counter()
    for image_id in sorted(set(questions) | set(sizes)):
        qs = questions.get(image_id, [])
        counts["questions"] += len(qs)
        if image_id in val_ids:
            counts["images_dropped_textvqa_val"] += 1  # none expected: the splits are disjoint
            continue
        if image_id not in info:
            counts["images_no_attribution"] += 1
            continue
        size = sizes.get(image_id)
        ws = scale_words(words.get(image_id, []), size, size) if size else []
        if size:
            kept, _ = textvqa_turns(qs, ws, size, lcfg, tcfg)
            counts["questions_kept_tiles"] += len(kept)
            counts["questions_kept_224"] += kept_at_224(qs, ws, size[1], old_lcfg)
            counts["questions_answer_not_in_ocr"] += sum(
                answer_box_height(a, ws) is None for _, a in qs
            )
        else:
            counts["questions_no_textocr"] += len(qs)
        row = catalog.open_images_row(pcfg["source"], image_id, None, info[image_id])
        records.append(
            {
                "image_id": image_id,
                "ann_width": size[0] if size else None,
                "ann_height": size[1] if size else None,
                "words": json.dumps(words.get(image_id, [])),
                "questions": json.dumps(qs),
                "caption": captions.get(image_id),
                **{k: row[k] for k in ("license_url", "url", "author", "flickr_id", "fetch_url")},
            }
        )
    counts["images"] = len(records)
    return records, counts


def plan_path(cfg: dict) -> str:
    return f"{cfg['catalog']['build_dir']}/plan.parquet"


def chunk_count(cfg: dict) -> int:
    n = pq.ParquetFile(plan_path(cfg)).metadata.num_rows
    return -(-n // cfg["photo_text"]["chunk_images"])


def chunk_records(cfg: dict, chunk: int) -> list[dict]:
    size = cfg["photo_text"]["chunk_images"]
    table = pq.read_table(plan_path(cfg))
    return table.slice(chunk * size, size).to_pylist()


def catalog_row(rec: dict, cfg: dict, caption: str | None, turns: list) -> dict:
    pcfg = cfg["photo_text"]
    key = f"{pcfg['source']}/{rec['image_id']}"
    return {
        "id": key,
        "source": pcfg["source"],
        "source_id": None,  # Open Images ids are hex strings; the id column holds it
        "text": caption,
        "captions": [caption] if caption else [],
        "qa": json.dumps(turns),
        "license": pcfg["license"],
        "license_url": rec["license_url"],
        "url": rec["url"],
        "author": rec["author"],
        "flickr_id": rec["flickr_id"],
        "image_key": key,
    }


def build_records(records: list[dict], cfg: dict, tokenizer, fetch=None) -> dict:
    """Download, store and turn one list of plan records. Returns rows,
    deferred rows, shard records, eval-side hashes and counts.

    `fetch(url) -> bytes | None` is fetch.download; tests pass a stub.
    """
    from concurrent.futures import ThreadPoolExecutor

    pcfg, ccfg = cfg["photo_text"], cfg["catalog"]
    fetch = fetch or download
    with ThreadPoolExecutor(max_workers=pcfg["fetch_workers"]) as pool:
        files = list(pool.map(lambda r: fetch(r["fetch_url"]), records))
    out = {"rows": [], "deferred": [], "shard": [], "eval_side": [], "counts": Counter()}
    counts = out["counts"]
    for rec, data in zip(records, files, strict=True):
        if data is None:
            counts["download_failed"] += 1
            continue
        key = f"{pcfg['source']}/{rec['image_id']}"
        record = shard_record(key, data, ccfg["max_side"], ccfg["jpeg_quality"], ccfg["max_pixels"])
        if record["width"] is None:
            counts["undecodable"] += 1
            continue
        size = (record["width"], record["height"])
        shrunk = (record["orig_width"], record["orig_height"]) != size
        counts["stored_shrunk" if shrunk else "stored_as_served"] += 1
        if rec["ann_width"] is None:
            rec = rec | {"ann_width": size[0], "ann_height": size[1]}  # TextVQA only: no boxes
        kept, deferred, turn_counts = image_turns(rec, size, cfg, tokenizer)
        counts.update(turn_counts)
        caption = rec["caption"]
        if caption and validate.text_problem(caption, cfg["validate"]):
            counts["captions_failing_validate"] += 1  # validate would drop the whole row
            caption = None
        if deferred:
            out["deferred"].append(catalog_row(rec, cfg, None, deferred))
        if not kept and not caption:
            counts["rows_without_turns"] += 1
            continue
        out["rows"].append(catalog_row(rec, cfg, caption, kept))
        out["shard"].append(record)
        out["eval_side"].append(eval_side_hashes(key, data, ccfg["eval_side"]))
    counts["rows_kept"] = len(out["rows"])
    counts["turns_deferred"] = sum(len(json.loads(r["qa"])) for r in out["deferred"])
    return out


def build_chunk(cfg: dict, chunk: int, tokenizer) -> dict:
    """One chunk of the plan: an image shard, a catalog part, a deferred part
    and an eval-side hash file. Same shapes as stage3_builders.build, so
    ingest and decontaminate read them unchanged."""
    start = time.time()
    pcfg, ccfg = cfg["photo_text"], cfg["catalog"]
    name, out_dir = pcfg["source"], ccfg["build_dir"]
    out = build_records(chunk_records(cfg, chunk), cfg, tokenizer)
    shard = f"{ccfg['build_shards_dir']}/{name}/{chunk:04d}.parquet"
    write_shard(out["shard"], Path(shard))
    for row in out["rows"]:
        row["image_shard"] = shard
    catalog.write_catalog(out["rows"], f"{out_dir}/parts/{name}_{chunk:04d}.parquet")
    catalog.write_catalog(out["deferred"], f"{out_dir}/deferred/{name}_{chunk:04d}.parquet")
    Path(f"{out_dir}/eval_side").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(out["eval_side"]), f"{out_dir}/eval_side/{name}_{chunk:04d}.parquet"
    )
    return {"chunk": chunk, **dict(out["counts"]), "seconds": round(time.time() - start, 1)}


def val_overlap(rows: list[dict], val_ids: set[str]) -> list[str]:
    """Row ids whose ImageID is a TextVQA val image (must be empty)."""
    return [r["id"] for r in rows if r["id"].split("/", 1)[1] in val_ids]
