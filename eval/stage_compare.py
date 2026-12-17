"""Stage 1 vs stage 2 captions on the same COCO val2017 images (Unit 10).

    uv run python -m eval.stage_compare --stage1 runs/train/<s1> --stage2 runs/train/<s2>

Takes the 12 val2017 images with the lowest image ids (the start of the COCO
CIDEr set), captions each with both checkpoints using the eval prompt and
greedy decoding (eval/track_b_eval.py), and writes into the stage-2 run folder:
- stage_compare.json: image id, stage-1 caption, stage-2 caption, first reference
- stage_compare.png: a grid, each image with its two captions under it

COCO val images are public, licensed eval images. The grid stays in runs/
(not committed, never redistributed).
"""

import argparse
import io
import json
import textwrap
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from eval import track_b_eval as ev
from pipeline.common import git_commit, load_config
from train.train import pick_device

IMAGES = 12
COLUMNS = 4
TILE = 224
TEXT_HEIGHT = 190
WRAP = 34  # characters per caption line at the default font


def captions_for(run_dir: Path, rows: list[dict], device) -> tuple[list[str], int]:
    model, cfg, tokenizer, step = ev.load_run(run_dir, device)
    items = [{"question": ev.COCO_PROMPT, "image": r["bytes"]} for r in rows]
    captions = ev.generate(model, tokenizer, cfg, device, items, ev.CAPTION_TOKENS)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return captions, step


def draw_grid(rows: list[dict], records: list[dict]) -> Image.Image:
    n_rows = (len(rows) + COLUMNS - 1) // COLUMNS
    grid = Image.new("RGB", (COLUMNS * TILE, n_rows * (TILE + TEXT_HEIGHT)), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default()
    for k, (row, rec) in enumerate(zip(rows, records, strict=True)):
        x, y = (k % COLUMNS) * TILE, (k // COLUMNS) * (TILE + TEXT_HEIGHT)
        image = Image.open(io.BytesIO(row["bytes"])).convert("RGB").resize((TILE, TILE))
        grid.paste(image, (x, y))
        text = [f"id {rec['image_id']}"]
        text += textwrap.wrap("S1: " + rec["stage1"], WRAP)[:5]
        text += textwrap.wrap("S2: " + rec["stage2"], WRAP)[:5]
        for i, line in enumerate(text):
            draw.text((x + 4, y + TILE + 4 + 15 * i), line, fill="black", font=font)
    return grid


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 vs stage 2 captions (Unit 10).")
    parser.add_argument("--stage1", required=True, help="stage-1 run directory")
    parser.add_argument("--stage2", required=True, help="stage-2 run directory")
    parser.add_argument("--pipeline-config", default=ev.PIPELINE_CONFIG)
    args = parser.parse_args()

    device = pick_device("auto")
    images = ev.coco_val_images(load_config(args.pipeline_config))
    rows = [images[i] for i in sorted(images)][:IMAGES]
    stage1, step1 = captions_for(Path(args.stage1), rows, device)
    stage2, step2 = captions_for(Path(args.stage2), rows, device)
    records = [
        {"image_id": r["source_id"], "stage1": a, "stage2": b, "reference": r["captions"][0]}
        for r, a, b in zip(rows, stage1, stage2, strict=True)
    ]
    out = Path(args.stage2)
    summary = {
        "stage1_run": Path(args.stage1).name,
        "stage1_step": step1,
        "stage2_run": out.name,
        "stage2_step": step2,
        "prompt": ev.COCO_PROMPT,
        "max_new_tokens": ev.CAPTION_TOKENS,
        "commit": git_commit(),
        "captions": records,
    }
    (out / "stage_compare.json").write_text(json.dumps(summary, indent=2) + "\n")
    draw_grid(rows, records).save(out / "stage_compare.png")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
