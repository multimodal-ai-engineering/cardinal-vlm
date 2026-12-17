"""v0.3 end to end on CPU, at toy size: stage rows -> pack with the tile budget
-> train.train (3 steps, top encoder block open) -> eval synth_charts ->
cardinal/doc_model.py runtime on a tall image. The geometry is v0.3's in
small: a 16 x 16 patch grid per view, pixel shuffle 4, 16 tokens per view,
tiles in any shape up to 9. Random weights; the real SmolLM2 tokenizer from
the local cache; no network."""

import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from PIL import Image

from model import tiling
from pipeline import pack
from pipeline.lance_io import SCORED_SCHEMA, write_images, write_rows

TILE = 64  # view size: 16 x 16 patches of 4 px, pixel shuffle 4 -> 16 tokens
TILING = {"tile_size": TILE, "max_tiles": 9, "slack": 0.2, "sources": ["s3_pubtabnet"]}


def jpeg(seed: int, size: tuple[int, int]) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    pixels = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(pixels).save(buf, "JPEG")
    return buf.getvalue()


def stage_rows() -> list[dict]:
    """A tall table (1 x 6 tiles), a square doc (2 x 2), a photo (1 view), a text-only row."""
    specs = [("tall", "s3_pubtabnet", (60, 380)), ("page", "s3_pubtabnet", (130, 130)),
             ("photo", "coco_train2017", (90, 70)), ("chat", "text_dolly", None)]  # fmt: skip
    rows = []
    for i, (name, source, size) in enumerate(specs):
        row = {"id": name, "source": source, "sha256": None, "width": None, "height": None,
               "text": None, "captions": [], "license": "x", "url": "u",
               "qa": json.dumps([["What is the total?", "312.50", "g"]])}  # fmt: skip
        if size:
            row |= {"sha256": f"sha{i}", "width": size[0], "height": size[1],
                    "image": jpeg(i, size)}  # fmt: skip
        rows.append(row)
    return rows


def train_config(tmp_path) -> dict:
    return {
        "run_name": "v03_smoke",
        "runs_root": str(tmp_path / "runs"),
        "images_uri": str(tmp_path / "images.lance"),
        "pack": {"packed_uri": str(tmp_path / "packed.lance"), "tokenizer": "smollm2",
                 "seq_len": 512, "image_tokens": 16, "image_token_id": -200, "tiling": TILING},
        "load": {"image_size": TILE},
        "model": {
            "init": "scratch", "lm_size": "360M",
            "vision": {"image_size": TILE, "patch_size": 4, "hidden_size": 16, "num_layers": 2,
                       "num_heads": 2, "mlp_size": 32},
            "pixel_shuffle": 4,
            "lm": {"hidden_size": 24, "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
                   "mlp_size": 48},
            "trainable": {"vision": False, "vision_top_layers": 1, "vision_lr_scale": 0.1,
                          "connector": True, "lm": True},
        },
        "train": {"variant": "v_smoke", "steps": 3, "seed": 0, "device": "cpu",
                  "precision": "fp32", "batch_size": 2, "lr": 1e-3, "min_lr": 1e-4,
                  "warmup_steps": 1, "weight_decay": 0.0, "betas": [0.9, 0.999], "grad_clip": 1.0,
                  "log_every": 1, "checkpoint_every": 0, "num_workers": 0},
    }  # fmt: skip


def test_v03_pack_train_eval_runtime(tmp_path):
    from train.train import train

    rows = stage_rows()
    write_images([r for r in rows if r["sha256"]], str(tmp_path / "images.lance"))
    write_rows(rows, str(tmp_path / "stage.lance"), "v_smoke", schema=SCORED_SCHEMA)
    cfg = train_config(tmp_path)

    # 1. Pack with the tile budget: the tall table is a 6 x 1 grid.
    pack_cfg = {"dataset_uri": str(tmp_path / "stage.lance"), "images_uri": cfg["images_uri"],
                "runs_dir": str(tmp_path / "runs_pipeline"), "seed": 0,
                "pack": cfg["pack"] | {"variants": ["v_smoke"], "captions_per_image": 1,
                                       "caption_prompt": "Describe."}}  # fmt: skip
    stats = pack.run(pack_cfg)["variants"]["v_smoke"]
    assert stats["samples"] == 4 and stats["samples_too_long"] == 0
    assert stats["views"] == (6 + 1) + (2 * 2 + 1) + 1  # tall, page, photo; text-only none

    # 2. Train 3 steps; only the top encoder block of the vision tower moves.
    run_dir = train(cfg)
    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert state["step"] == 3
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["trainable_params"] < meta["params"]

    # 3. Eval: synth_charts on two held-out-format rows, tiled with the run's budget.
    chart_rows = [{"id": f"c{i}", "family": "bar", "unseen_family": bool(i), "labeled": True,
                   "image": jpeg(10 + i, (150, 90)), "width": 150, "height": 90,
                   "qa": json.dumps([["What value does the chart show for Jan?", "12.5", "value"]])}
                  for i in range(2)]  # fmt: skip
    pq.write_table(pa.Table.from_pylist(chart_rows), tmp_path / "charts.parquet")
    (tmp_path / "pipeline.yaml").write_text(
        yaml.safe_dump({"eval_sets": {"synth_charts_parquet": str(tmp_path / "charts.parquet")}})
    )
    from eval.track_b_eval import evaluate

    (result,) = evaluate(run_dir, "synth_charts", None, "cpu", str(tmp_path / "pipeline.yaml"))
    assert result["questions"] == 2 and result["tiled"] is True
    assert 0.0 <= result["synth_charts_relaxed_accuracy"] <= 1.0

    # 4. Runtime: the checkpoint's own config drives view size, tokens and grid.
    from cardinal import doc_model

    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "checkpoint.pt").write_bytes((run_dir / "checkpoint.pt").read_bytes())
    pack.load_tokenizer().save_pretrained(folder)
    loaded = doc_model.load(folder, torch.device("cpu"))
    tall = Image.open(io.BytesIO(jpeg(20, (100, 700))))
    ids, pixels = doc_model.image_inputs(loaded, tall)
    grid = tiling.grid_for(100, 700, TILING)  # shrunk to 9 tiles' area: 73 x 508 -> 8 x 1
    assert grid == (8, 1) and pixels.shape == (9, 3, TILE, TILE)
    assert ids.count(-200) == 9 * 16
    out = doc_model.generate(loaded, ids + loaded.encode("Question: Total?\nAnswer:"), pixels, 4)
    assert len(out) <= 4
