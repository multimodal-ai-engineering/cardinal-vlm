"""Unit 8 experiment: semantic dedup at a strict (0.97) vs. loose (0.90) threshold.

Runs the real `pipeline.dedup.drop_semantic` on the sample's COCO photos (embeddings
from the score stage; the few rows score already dropped are re-embedded here) and
saves a grid of every removed pair: kept photo on the left, removed photo on the right.
"""

import io

from PIL import Image, ImageDraw

from pipeline.dedup import drop_semantic
from pipeline.lance_io import ImageStore, read_rows
from pipeline.score import Siglip

URI, IMAGES = "data/lance/sample.lance", "data/lance/images.lance"
store = ImageStore(IMAGES)
rows, _ = read_rows(URI, "decontaminated")
scored, _ = read_rows(URI, "scored")
emb = {r["id"]: r["embedding"] for r in scored if r.get("embedding") is not None}
rows = [r for r in rows if r["source"] != "track_a"]
missing = [r for r in rows if r["id"] not in emb]
if missing:
    images = [Image.open(io.BytesIO(d)).convert("RGB") for d in store.get([r["sha256"] for r in missing])]
    for r, e in zip(missing, Siglip(device="cpu").embed_images(images)):
        emb[r["id"]] = e.tolist()
for r in rows:
    r["embedding"] = emb[r["id"]]
by_id = {r["id"]: r for r in rows}
print(f"{len(rows)} COCO photos ({len(missing)} re-embedded)")


def grid(removed, path, max_pairs=24):
    T = 112
    pairs = removed[:max_pairs]
    sheet = Image.new("RGB", (4 * T * 2 + 3 * 8, ((len(pairs) + 3) // 4) * (T + 14)), "white")
    d = ImageDraw.Draw(sheet)
    for k, rem in enumerate(pairs):
        kept, gone = by_id[rem["match"]], by_id[rem["id"]]
        x, y = (k % 4) * (2 * T + 8), (k // 4) * (T + 14)
        for dx, row in ((0, kept), (T, gone)):
            im = Image.open(io.BytesIO(store.get([row["sha256"]])[0])).convert("RGB")
            im.thumbnail((T, T)); sheet.paste(im, (x + dx, y))
        d.text((x + 2, y + T), f"{k + 1}", fill="black")
    sheet.save(path)


for name, thr in [("strict", 0.97), ("loose", 0.90)]:
    kept, removed = drop_semantic([dict(r) for r in rows], thr)
    path = f"runs/units/unit08_semantic_{name}.png"
    if removed:
        grid(removed, path)
    print(f"{name} ({thr}): removed {len(removed)} of {len(rows)}" + (f" -> {path} (first 24 pairs)" if removed else ""))
