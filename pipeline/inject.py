"""Known-bad rows added at ingest, so each later stage provably removes something.

Every injected row has `injected` set to the problem it carries. Stage stats
report how many injected rows each stage removed, and the smoke test checks
that every injected row is gone by the end.

| injected value   | caught by      | how it is made                                   |
| ---------------- | -------------- | ------------------------------------------------ |
| corrupt          | validate       | a valid file cut in half                         |
| too_small        | validate       | a 16x16 image                                    |
| non_english      | validate       | a German caption                                 |
| exact_dup        | dedup          | byte copy of an earlier row                      |
| near_dup         | dedup (pHash)  | resized, JPEG re-encoded copy of a photo         |
| eval_exact       | decontaminate  | byte copy of an eval image                       |
| eval_near        | decontaminate  | resized, JPEG re-encoded copy of an eval photo   |
| eval_caption     | decontaminate  | a training row whose caption is an eval caption  |
"""

import random

from pipeline.common import decode_image, encode_jpeg, encode_png
from pipeline.sources import TRACK_A_LICENSE, procedural_photo

# Seeds for procedural photos, far from anything else so they never collide.
PHOTO_SEED_BASE = 9_000_000


def blank_row(row_id: str, image: bytes, text: str, injected: str) -> dict:
    return {
        "id": f"inject/{row_id}",
        "source": "injected",
        "source_id": None,
        "image": image,
        "text": text,
        "captions": [text],
        "qa": "[]",
        "license": TRACK_A_LICENSE,
        "license_url": None,
        "url": None,
        "injected": injected,
    }


def copy_row(row: dict, row_id: str, injected: str, image: bytes | None = None) -> dict:
    out = dict(row)
    out["id"] = f"inject/{row_id}"
    out["injected"] = injected
    if image is not None:
        out["image"] = image
    return out


def near_copy(data: bytes) -> bytes:
    """Resize to 94% and re-encode as JPEG: new bytes, same picture."""
    image = decode_image(data).convert("RGB")
    w, h = image.size
    return encode_jpeg(image.resize((max(1, w * 94 // 100), max(1, h * 94 // 100))), quality=70)


# ---------------------------------------------------------------------------
# Rows that validate should drop
# ---------------------------------------------------------------------------


def validate_bait(rows: list[dict], n_corrupt: int) -> list[dict]:
    out = []
    for i in range(n_corrupt):
        data = rows[i]["image"]
        out.append(copy_row(rows[i], f"corrupt/{i}", "corrupt", image=data[: len(data) // 2]))
    tiny = encode_png(procedural_photo(PHOTO_SEED_BASE - 1, size=(16, 16)))
    out.append(blank_row("too_small/0", tiny, "A small square of colored noise.", "too_small"))
    photo = encode_png(procedural_photo(PHOTO_SEED_BASE - 2))
    out.append(
        blank_row("non_english/0", photo, "Ein Hund läuft über die grüne Wiese.", "non_english")
    )
    return out


# ---------------------------------------------------------------------------
# Rows that dedup should drop
# ---------------------------------------------------------------------------


def dedup_bait(rows: list[dict], n_exact: int, n_near: int, rng: random.Random) -> list[dict]:
    out = []
    for i, row in enumerate(rng.sample(rows, n_exact)):
        out.append(copy_row(row, f"exact_dup/{i}", "exact_dup"))
    for i in range(n_near):
        # The original photo is a normal row; its near copy is the injected one.
        data = encode_png(procedural_photo(PHOTO_SEED_BASE + i))
        caption = "A smooth field of mixed colors."
        out.append(blank_row(f"photo/{i}", data, caption, injected=None))
        out.append(blank_row(f"near_dup/{i}", near_copy(data), caption, "near_dup"))
    return out


# ---------------------------------------------------------------------------
# Rows that decontaminate should drop
# ---------------------------------------------------------------------------


def eval_bait(eval_rows: list[dict], eval_captions: list[str], n: int) -> list[dict]:
    """Copies of eval images and captions placed into training data.

    `eval_rows` are eval images (Track A eval scenes, COCO val photos). Near
    copies are made only from photos, since pHash is not used on Track A.
    """
    scenes = [r for r in eval_rows if r["source"] == "track_a"]
    photos = [r for r in eval_rows if r["source"] != "track_a"]
    out = []
    for i, row in enumerate(scenes[:n] + photos[:n]):
        out.append(copy_row(row, f"eval_exact/{i}", "eval_exact"))
    # Take near copies from photos not already copied exactly.
    for i, row in enumerate(photos[n : 2 * n]):
        out.append(copy_row(row, f"eval_near/{i}", "eval_near", image=near_copy(row["image"])))
    for i, caption in enumerate(eval_captions[:n]):
        data = encode_png(procedural_photo(PHOTO_SEED_BASE + 1000 + i))
        out.append(blank_row(f"eval_caption/{i}", data, caption, "eval_caption"))
    return out


def all_bait(
    rows: list[dict], eval_rows: list[dict], eval_captions: list[str], cfg: dict
) -> list[dict]:
    rng = random.Random(cfg["seed"])
    inj = cfg["inject"]
    return (
        validate_bait(rows, inj["corrupt"])
        + dedup_bait(rows, inj["exact_dups"], inj["near_dups"], rng)
        + eval_bait(eval_rows, eval_captions, inj["eval_copies"])
    )
