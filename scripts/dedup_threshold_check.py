"""Semantic dedup at 0.95 vs. 0.97 on the full stage-1 data (Modal, CPU only).

An earlier plan proposed raising the stage-1 semantic dedup threshold from
0.95 to 0.97. Unit 8 tested that on the 2,000-row sample
(scripts/units/unit08_threshold.py); this runs the same check on the full
stage-1 table on the Volume `cardinal-data`.

Why it reads two versions: the `scored` version already had dedup at 0.95
applied, so the rows 0.95 removed are missing from it and their embeddings
were never stored. The check rebuilds score's input instead:

1. rows of `decontaminated` (score's input), in that order;
2. embeddings of the rows that survived, from `scored`;
3. the 1,697-ish removed rows re-embedded here with the same pinned SigLIP2
   (on CPU; the pipeline ran on an L4, so cosines can differ in the last
   digits).

Then it runs the real `pipeline.dedup.drop_semantic` at both thresholds and
saves two grids: pairs removed at 0.95 but kept at 0.97 (the band), and pairs
removed at 0.97. Each pair is kept image | removed image, with captions and
the cosine.

    uv run modal run --detach scripts/dedup_threshold_check.py

Outputs (local): runs/dedup_threshold_check/{stats.json,*.png} and
docs/data_report/pipeline_full/dedup_band_095_097.png, dedup_097.png.
"""

import io
import json
import subprocess
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
VOL = "/vol"
URI = "data/lance/full/stage1.lance"  # configs/pipeline_full.yaml: dataset_uri
IMAGES_URI = "data/lance/full/images.lance"  # configs/pipeline_full.yaml: images_uri
THRESHOLDS = (0.95, 0.97)
BAND_PAIRS, STRICT_PAIRS = 48, 24
MAX_PNG_BYTES = 1_500_000
SEED = 0

app = modal.App("cardinal-dedup-threshold-check")
volume = modal.Volume.from_name("cardinal-data", version=2)

# Same pinned requirements as scripts/modal_pipeline.py (generated from uv.lock).
# Defined here rather than imported because that file is being edited.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(requirements=[str(REPO / "scripts" / "modal_requirements.txt")])
    .env({"HF_HOME": f"{VOL}/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_python_source("pipeline", "model")  # pipeline.models reads model/pins.py
)


# ---------------------------------------------------------------------------
# Rows with embeddings, in score's input order
# ---------------------------------------------------------------------------


def load_rows():
    """Rows of `decontaminated` with an `embedding` each, plus the re-embedded ids."""
    import lance
    import numpy as np
    from PIL import Image

    from pipeline.lance_io import ImageStore
    from pipeline.score import Siglip

    # Only the columns we need: read_rows would turn 240k embeddings into
    # Python floats (~6 GB).
    base = lance.dataset(URI, version="decontaminated")
    rows = base.to_table(columns=["id", "source", "text", "sha256"]).to_pylist()
    scored = lance.dataset(URI, version="scored").to_table(columns=["id", "embedding"])
    flat = scored.column("embedding").combine_chunks().flatten().to_numpy()
    emb = flat.reshape(len(scored), -1).astype(np.float32)
    pos = {key: i for i, key in enumerate(scored.column("id").to_pylist())}

    store = ImageStore(IMAGES_URI)
    missing = [r for r in rows if r["id"] not in pos]
    siglip = Siglip(device="cpu")
    for start in range(0, len(missing), 64):
        batch = missing[start : start + 64]
        images = [
            Image.open(io.BytesIO(d)).convert("RGB")
            for d in store.get([r["sha256"] for r in batch])
        ]
        for r, e in zip(batch, siglip.embed_images(images), strict=True):
            r["embedding"] = e.astype(np.float32)
    for r in rows:
        if r["id"] in pos:
            r["embedding"] = emb[pos[r["id"]]]
    return rows, store, {r["id"] for r in missing}, base.version


# ---------------------------------------------------------------------------
# Grid: kept | removed, captions under each image, cosine under the pair
# ---------------------------------------------------------------------------


def wrap(text: str, width: int, lines: int) -> list[str]:
    text = (text or "").replace("\n", " ")[:60]
    out = [text[i : i + width] for i in range(0, len(text), width)]
    return out[:lines]


def grid_png(pairs, store, title: str) -> bytes:
    """pairs: (kept_row, removed_row, cosine). PNG bytes under MAX_PNG_BYTES."""
    from PIL import Image, ImageDraw, ImageFont

    T, gap, per_row, text_h = 150, 10, 4, 52
    font = ImageFont.load_default(size=11)
    cell_w, cell_h = 2 * T + 4, T + text_h
    width = per_row * cell_w + (per_row - 1) * gap
    rows_n = (len(pairs) + per_row - 1) // per_row
    sheet = Image.new("RGB", (width, 24 + rows_n * (cell_h + gap)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 4), title, fill="black", font=font)
    keys = [r["sha256"] for kept, gone, _ in pairs for r in (kept, gone)]
    blobs = dict(zip(keys, store.get(keys), strict=True))
    for k, (kept, gone, cos) in enumerate(pairs):
        x = (k % per_row) * (cell_w + gap)
        y = 24 + (k // per_row) * (cell_h + gap)
        for dx, row in ((0, kept), (T + 4, gone)):
            im = Image.open(io.BytesIO(blobs[row["sha256"]])).convert("RGB")
            im.thumbnail((T, T))
            sheet.paste(im, (x + dx, y))
            for j, line in enumerate(wrap(row["text"], 26, 3)):
                draw.text((x + dx, y + T + 2 + 12 * j), line, fill="black", font=font)
        draw.text((x, y + T + 38), f"#{k + 1} cos {cos:.4f}  ({gone['source']})", fill="blue", font=font)

    # Photos make large PNGs; fewer colors, then smaller, until under the cap.
    for colors, scale in ((256, 1.0), (128, 1.0), (128, 0.85), (96, 0.7), (64, 0.6)):
        im = sheet if scale == 1.0 else sheet.resize((int(width * scale), int(sheet.height * scale)))
        buf = io.BytesIO()
        im.quantize(colors=colors, method=Image.Quantize.MEDIANCUT).save(buf, "PNG", optimize=True)
        if buf.tell() <= MAX_PNG_BYTES:
            break
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Check
# ---------------------------------------------------------------------------


@app.function(image=image, volumes={VOL: volume}, cpu=8, memory=24576, timeout=3600)
def check(commit: str) -> dict:
    import os
    from collections import Counter

    import numpy as np

    from pipeline.dedup import drop_semantic

    os.chdir(VOL)
    start = time.time()
    rows, store, reembedded, base_version = load_rows()
    t_load = time.time() - start
    by_id = {r["id"]: r for r in rows}

    removed, seconds = {}, {}
    for thr in THRESHOLDS:
        t = time.time()
        _, gone = drop_semantic(rows, thr)
        removed[thr] = {g["id"]: g["match"] for g in gone}
        seconds[thr] = round(time.time() - t, 1)

    def cos(a, b):
        return float(np.dot(by_id[a]["embedding"], by_id[b]["embedding"]))

    def per_source(ids):
        return dict(Counter(by_id[i]["source"] for i in ids))

    lo, hi = removed[0.95], removed[0.97]
    band = sorted(i for i in lo if i not in hi)
    band_cos = [cos(lo[i], i) for i in band]
    rng = np.random.default_rng(SEED)
    band_shown = sorted(rng.choice(len(band), min(BAND_PAIRS, len(band)), replace=False).tolist())
    strict_ids = sorted(hi)
    strict_shown = sorted(rng.choice(len(strict_ids), min(STRICT_PAIRS, len(strict_ids)), replace=False).tolist())

    band_pairs = [(by_id[lo[band[k]]], by_id[band[k]], band_cos[k]) for k in band_shown]
    strict_pairs = [
        (by_id[hi[strict_ids[k]]], by_id[strict_ids[k]], cos(hi[strict_ids[k]], strict_ids[k]))
        for k in strict_shown
    ]
    pipeline_removed = {json.loads(line)["id"] for line in open("runs/full_stage1/score/removed.jsonl")}
    stats = {
        "run_id": "modal-dedup-threshold-check",
        "commit": commit,
        "seed": SEED,
        "dataset_uri": URI,
        "rows_from": f"decontaminated (v{base_version}) + embeddings from scored",
        "rows": len(rows),
        "rows_by_source": per_source(by_id),
        "reembedded_on_cpu": len(reembedded),
        "rows_pipeline_removed_at_0.95": len(pipeline_removed),
        "rows_this_run_removed_at_0.95_also_in_pipeline": len(set(lo) & pipeline_removed),
        "removed": {str(t): len(removed[t]) for t in THRESHOLDS},
        "removed_by_source": {str(t): per_source(removed[t]) for t in THRESHOLDS},
        "removed_at_0.97_not_at_0.95": len(set(hi) - set(lo)),
        "band_size": len(band),
        "band_by_source": per_source(band),
        "band_cosine_min": round(min(band_cos), 4) if band_cos else None,
        "band_cosine_max": round(max(band_cos), 4) if band_cos else None,
        "band_shown": [
            {"n": n + 1, "kept": k["id"], "removed": g["id"], "cos": round(c, 4)}
            for n, (k, g, c) in enumerate(band_pairs)
        ],
        "strict_shown": [
            {"n": n + 1, "kept": k["id"], "removed": g["id"], "cos": round(c, 4)}
            for n, (k, g, c) in enumerate(strict_pairs)
        ],
        "seconds": {"load_and_reembed": round(t_load, 1), **{str(t): s for t, s in seconds.items()}},
    }
    pngs = {
        "dedup_band_095_097.png": grid_png(
            band_pairs, store, f"Removed at 0.95, kept at 0.97: {len(band_pairs)} of {len(band)} (kept | removed)"
        ),
        "dedup_097.png": grid_png(
            strict_pairs, store, f"Removed at 0.97: {len(strict_pairs)} of {len(hi)} (kept | removed)"
        ),
    }
    stats["seconds"]["total"] = round(time.time() - start, 1)
    # Also on the Volume, so a dropped local client does not lose the result
    # (run with `modal run --detach`, then `modal volume get`).
    out = Path(VOL) / "runs" / "dedup_threshold_check"
    out.mkdir(parents=True, exist_ok=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    for name, data in pngs.items():
        (out / name).write_bytes(data)
    volume.commit()
    return {"stats": stats, "pngs": pngs}


@app.local_entrypoint()
def main() -> None:
    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    out = check.remote(commit)
    run_dir = REPO / "runs" / "dedup_threshold_check"
    docs = REPO / "docs" / "data_report" / "pipeline_full"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "stats.json").write_text(json.dumps(out["stats"], indent=2) + "\n")
    for name, data in out["pngs"].items():
        (run_dir / name).write_bytes(data)
        (docs / name).write_bytes(data)
        print(f"{name}: {len(data) / 1e6:.2f} MB")
    s = out["stats"]
    print(json.dumps({k: v for k, v in s.items() if k not in ("band_shown", "strict_shown")}, indent=2))
