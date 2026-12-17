"""Stage 2: validate.

Reads `raw`, writes `validated`. Image bytes come from the images table by
sha256. A row is dropped for the first check it fails:

1. corrupt      - the image bytes do not fully decode
2. too_small / too_large / bad_aspect - size and aspect ratio limits
3. caption_length - caption word count outside [min_words, max_words]
4. not_english  - a cheap check: mostly ASCII letters and at least one common
                  English function word. Good enough to catch other
                  languages and junk; not a language model.

Checks 3 and 4 apply to the caption (`text`). Stage-2 QA rows from The
Cauldron have no caption, so they get the image checks only; their
questions are checked against eval text in stage 4.

    uv run python -m pipeline.validate --config configs/pipeline.yaml
"""

import argparse
import re
import time

from pipeline.common import STAGE_TAGS, decode_image, load_config, removal, write_stats
from pipeline.lance_io import ImageStore, read_rows, write_rows

STAGE = "validate"
INPUT_TAG = STAGE_TAGS["ingest"]

ENGLISH_FUNCTION_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "on",
        "in",
        "at",
        "with",
        "and",
        "is",
        "are",
        "to",
        "by",
        "near",
        "next",
        "from",
        "two",
        "three",
        "some",
    ]
)


def image_problem(data: bytes, limits: dict) -> str | None:
    try:
        width, height = decode_image(data).size
    except Exception:  # noqa: BLE001 - PIL raises several types for bad files
        return "corrupt"
    if min(width, height) < limits["min_side"]:
        return "too_small"
    if max(width, height) > limits["max_side"]:
        return "too_large"
    if max(width, height) / min(width, height) > limits["max_aspect"]:
        return "bad_aspect"
    return None


def looks_english(text: str, min_ascii_ratio: float) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    ascii_ratio = sum(c.isascii() for c in letters) / len(letters)
    words = set(re.findall(r"[a-z]+", text.lower()))
    return ascii_ratio >= min_ascii_ratio and bool(words & ENGLISH_FUNCTION_WORDS)


def text_problem(text: str | None, limits: dict) -> str | None:
    n_words = len((text or "").split())
    if not limits["min_words"] <= n_words <= limits["max_words"]:
        return "caption_length"
    if not looks_english(text, limits["min_ascii_ratio"]):
        return "not_english"
    return None


def row_problem(row: dict, data: bytes, limits: dict) -> str | None:
    problem = image_problem(data, limits)
    if problem or row["text"] is None and row.get("qa") not in (None, "[]"):
        return problem
    return text_problem(row["text"], limits)


def run(cfg: dict) -> dict:
    start = time.time()
    limits = cfg[STAGE]
    rows, in_version = read_rows(cfg["dataset_uri"], INPUT_TAG)
    images = ImageStore(cfg["images_uri"])

    kept, removed = [], []
    for row, data in images.iter_rows(rows):
        problem = row_problem(row, data, limits)
        if problem:
            removed.append(removal(row, problem))
        else:
            kept.append(row)

    ds = write_rows(kept, cfg["dataset_uri"], STAGE_TAGS[STAGE])
    stats = {
        "input_version": in_version,
        "input_tag": INPUT_TAG,
        "output_version": ds.version,
        "output_tag": STAGE_TAGS[STAGE],
        "rows_in": len(rows),
        "rows_out": len(kept),
        "images_version": images.version,
        "seconds": round(time.time() - start, 2),
    }
    return write_stats(cfg, STAGE, stats, removed, images)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: validate images and captions.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    stats = run(load_config(parser.parse_args().config))
    print(f"validate: {stats['rows_in']} -> {stats['rows_out']} rows {stats['removed_by_reason']}")


if __name__ == "__main__":
    main()
