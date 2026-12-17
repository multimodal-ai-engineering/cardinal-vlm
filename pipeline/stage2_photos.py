"""Photo rows for the broadened stage 2: one row per image, turns grouped by source.

| source          | images                                  | turns (group)                                |
| --------------- | --------------------------------------- | -------------------------------------------- |
| coco_train2017  | license ids 4, 5, 7, 8 (as stage 1)     | caption; VQAv2 train (vqav2); VisDial train   |
|                 |                                         | dialog (visdial); lnqa when matched (lnqa)   |
| open_images     | the 189,000 stage-1 images              | narrative caption; lnqa when matched (lnqa)  |
| textvqa         | TextVQA / TextOCR train (Open Images)   | TextCaps caption; TextVQA questions (textvqa) |
|                 |                                         | and the largest word from TextOCR (textocr)  |

A turn is [question, answer, group]. pack.py splits each group into
conversations of 2-5 turns, so VisDial rounds stay in order and in one
conversation per five rounds.

TextVQA and TextOCR turns read text, so they go through the text-height rule
(legibility.py): the OCR boxes of the answer words, scaled to 224 px, must be
at least `min_text_px` tall. TextVQA questions whose answer is not found in
the image's OCR words are deferred too: their text height is unknown.
"""

import json
from collections import Counter

from pipeline import catalog, legibility


def group(turns: list[list[str]], name: str, limit: int | None = None) -> list[list[str]]:
    return [[q, a, name] for q, a in turns[:limit]]


def visdial_dialogs(path: str) -> dict[int, list[list[str]]]:
    """COCO image id -> [[question, answer], ...] for the 10 rounds of its dialog."""
    with open(path) as f:
        data = json.load(f)["data"]
    questions, answers = data["questions"], data["answers"]
    out = {}
    for d in data["dialogs"]:
        out[d["image_id"]] = [
            [questions[r["question"]].capitalize() + "?", answers[r["answer"]].capitalize() + "."]
            for r in d["dialog"]
        ]
    return out


def ocr_words(path: str) -> tuple[dict, dict]:
    """TextOCR train: image id -> image height, and image id -> [(word, box height)]."""
    with open(path) as f:
        data = json.load(f)
    heights = {i: im["height"] for i, im in data["imgs"].items()}
    words: dict[str, list] = {}
    for ann in data["anns"].values():
        text = ann["utf8_string"]
        if text and text != ".":
            words.setdefault(ann["image_id"], []).append((text.lower(), ann["bbox"][3]))
    return heights, words


def textvqa_turns(entries, height, words, lcfg) -> tuple[list, list]:
    """Keep a question if every answer word is an OCR word at least min_text_px tall at 224 px."""
    kept, deferred = [], []
    for q, a in entries:
        boxes = [h for w, h in words for t in a.lower().split() if w == t]
        found = {w for w, _ in words} >= set(a.lower().split())
        tall = (
            found and boxes and legibility.text_px(min(boxes), height, lcfg) >= lcfg["min_text_px"]
        )
        (kept if tall else deferred).append([q, a, "textvqa"])
    return kept, deferred


def largest_word_turn(height, words, lcfg) -> list | None:
    long_words = [(w, h) for w, h in words if len(w) >= 2]
    if not long_words:
        return None
    word, h = max(long_words, key=lambda wh: wh[1])
    if legibility.text_px(h, height, lcfg) < lcfg["min_text_px"]:
        return None
    return ["What is the largest text in this image?", word, "textocr"]


def textvqa_rows(cfg: dict, info: dict, textcaps: dict) -> tuple[list, list, Counter]:
    """One row per TextVQA / TextOCR train image. Returns (rows, deferred rows, counts)."""
    ccfg, lcfg = cfg["catalog"], cfg["legibility"]
    with open(ccfg["textvqa_train"]) as f:
        questions = json.load(f)["data"]
    by_image: dict[str, list] = {}
    for q in questions:
        top = Counter(q["answers"]).most_common(1)[0][0]
        by_image.setdefault(q["image_id"], []).append([q["question"], top])
    heights, words = ocr_words(ccfg["textocr_train"])
    rows, deferred_rows, counts = [], [], Counter()
    for image_id in sorted(set(by_image) | set(words)):
        if image_id not in info:
            counts["no_attribution"] += 1  # not in the Open Images image list: skip
            continue
        height = heights.get(image_id)
        kept, deferred = ([], [[q, a, "textvqa"] for q, a in by_image.get(image_id, [])])
        if height is not None:
            kept, deferred = textvqa_turns(
                by_image.get(image_id, []), height, words.get(image_id, []), lcfg
            )
            largest = largest_word_turn(height, words.get(image_id, []), lcfg)
            if largest:
                kept.append(largest)
        counts["turns_kept"] += len(kept)
        counts["turns_deferred"] += len(deferred)
        caption = textcaps.get(image_id)
        row = catalog.open_images_row("textvqa", image_id, caption, info[image_id])
        row["captions"] = [caption] if caption else []
        if deferred:
            deferred_rows.append(row | {"qa": json.dumps(deferred)})
        if not kept and not caption:
            counts["rows_deferred"] += 1
            continue
        rows.append(row | {"qa": json.dumps(kept[: ccfg["max_qa_turns"]])})
    counts["rows_kept"] = len(rows)
    return rows, deferred_rows, counts


def photo_rows(cfg, stage1, vqa, visdial, lnqa_turns) -> tuple[list, Counter]:
    """COCO and Open Images rows with their turn groups."""
    ccfg = cfg["catalog"]
    rows, counts = [], Counter()
    for row in stage1:
        if row["source"] not in ("coco_train2017", "open_images"):
            continue
        turns = []
        if row["source"] == "coco_train2017":
            turns += group(vqa.get(row["source_id"], []), "vqav2", ccfg["max_qa_turns"])
            turns += group(visdial.get(row["source_id"], []), "visdial")
        turns += group(lnqa_turns.get(row["image_key"], []), "lnqa", ccfg["max_lnqa_turns"])
        counts.update(t[2] for t in turns)
        counts[f"rows_{row['source']}"] += 1
        counts[f"rows_{row['source']}_with_lnqa"] += row["image_key"] in lnqa_turns
        rows.append({**row, "qa": json.dumps(turns)})
    return rows, counts
