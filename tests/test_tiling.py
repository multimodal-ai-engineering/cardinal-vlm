"""Stage 3: tile grids, marker tokens, packing tiled and text-only samples, and a
tiny forward/backward on CPU. No network; random weights."""

import numpy as np
import pytest
import torch
from PIL import Image

from model import tiling
from model.lm import LMConfig
from model.vision import VisionConfig
from model.vlm import IMAGE_TOKEN_ID, VLM
from pipeline import load, pack
from train.train import to_model_inputs

P = IMAGE_TOKEN_ID


# ---------------------------------------------------------------------------
# Grid choice and views
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "size, grid",
    [
        ((224, 224), (1, 1)),  # one tile's worth: no tiling
        ((300, 300), (1, 1)),  # 300 / 224 = 1.34 rounds to 1: no 2x upscale
        ((512, 384), (2, 2)),  # a stage-2 stored image (512 px long side)
        ((672, 672), (3, 3)),
        ((2000, 2000), (3, 3)),  # large: shrunk to 672 first, never more than 3 x 3
        ((672, 224), (1, 3)),  # wide strip: rows x cols follows the aspect ratio
        ((448, 672), (3, 2)),  # portrait page
        ((1700, 2200), (3, 2)),  # letter page scan: 519 x 672 after shrinking
        ((100, 40), (1, 1)),  # tiny: never more than one view
    ],
)
def test_choose_grid(size, grid):
    assert tiling.choose_grid(*size) == grid


def test_eval_max_side_matches_training_store():
    # A 1024 px eval chart, with training images stored at 512 px, gets the
    # grid a 512 px training image of the same shape got.
    assert tiling.choose_grid(1024, 768, max_side=512) == tiling.choose_grid(512, 384)
    assert tiling.choose_grid(1024, 768) == (2, 3)  # 672 x 504 at the default max side


def test_view_count_and_cut_views_order():
    assert tiling.view_count((1, 1)) == 1
    assert tiling.view_count((3, 3)) == 10
    # Each quadrant a different color, so the tile order is visible.
    image = Image.new("RGB", (64, 64))
    for i, (x, y) in enumerate([(0, 0), (32, 0), (0, 32), (32, 32)]):
        image.paste((60 * (i + 1), 0, 0), (x, y, x + 32, y + 32))
    views = tiling.cut_views(image, (2, 2), tile=32)
    assert len(views) == 5 and all(v.size == (32, 32) for v in views)
    reds = [np.asarray(v)[16, 16, 0] for v in views[:4]]
    assert reds == [60, 120, 180, 240]  # row by row, left to right
    assert len(tiling.cut_views(image, (1, 1), tile=32)) == 1


def test_marker_tokens_with_smollm2_tokenizer():
    tok = pack.load_tokenizer()
    ids, is_marker = tiling.image_token_ids(
        (3, 3), lambda t: pack.encode(tok, t), image_tokens=49, image_token_id=P
    )
    assert ids.count(P) == 490  # 10 views x 49
    assert sum(is_marker) == 90  # 9 x 9 marker tokens + 3 newlines + 6 for "\n<global-img>"
    assert len(ids) == 580
    assert tok.decode([i for i in ids if i != P]).startswith("<row_1_col_1><row_1_col_2>")
    single, _ = tiling.image_token_ids((1, 1), lambda t: pack.encode(tok, t), 49, P)
    assert single == [P] * 49  # photos: exactly the stage-2 layout


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


class WordTokenizer:
    """One id per word (its length); "\\n" and other blank text -> [99]."""

    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [len(w) for w in text.split()] or [99]}


PCFG = {
    "image_tokens": 4,
    "image_token_id": P,
    "seq_len": 128,
    "caption_prompt": "Describe.",
    "captions_per_image": 1,
    "tiling": {"tile_size": 32, "max_grid": 3, "sources": ["docs"]},
}


def stage_row(id_, source, sha256="h", width=64, height=64, qa=None):
    return {
        "id": id_, "source": source, "sha256": sha256, "width": width, "height": height,
        "text": None, "captions": None, "qa": qa or '[["What is it?", "red"]]',
    }  # fmt: skip


def test_grid_for_is_per_source():
    assert pack.grid_for(stage_row("a", "docs"), PCFG) == (2, 2)
    assert pack.grid_for(stage_row("b", "coco_train2017"), PCFG) == (1, 1)
    assert pack.grid_for(stage_row("c", "docs", sha256=None), PCFG) is None
    assert pack.grid_for(stage_row("d", "docs"), PCFG | {"tiling": None}) == (1, 1)


def test_tiled_sample_mask_covers_answer_newline_and_eos_only():
    ids, mask = pack.tokenize_sample([("What is it?", "red")], WordTokenizer(), PCFG, (2, 2))
    # 4 tiles: marker (1 word) + 4 placeholders each, a newline after each
    # row, then "\n<global-img>" (1 word) + 4 placeholders.
    image = 4 * (1 + 4) + 2 + 1 + 4
    assert ids.count(P) == 5 * 4
    prompt = 5  # "Question:", "What", "is", "it?", "Answer:"
    assert mask == [0] * (image + prompt) + [1, 1, 1]  # "red", newline, eos
    assert ids[image + prompt :] == [3, 99, 0]


def test_text_only_sample_has_no_placeholders():
    ids, mask = pack.tokenize_sample([("Hi?", "yes")], WordTokenizer(), PCFG, grid=None)
    assert P not in ids
    assert mask == [0, 0, 0, 1, 1, 1]  # "Question:", "Hi?", "Answer:", "yes", newline, eos


def test_pack_bin_mixes_tiled_single_and_text_only_samples():
    rows = [stage_row("doc", "docs", "d"), stage_row("photo", "coco", "p"),
            stage_row("chat", "text", sha256=None)]  # fmt: skip
    samples = pack.build_samples(rows, WordTokenizer(), PCFG)
    packed = pack.pack_bin(samples, pad_id=0, pcfg=PCFG)
    assert packed["image_sha256"] == ["d", "p"]  # the text-only sample has no image
    assert packed["tile_rows"] == [2, 1] and packed["tile_cols"] == [2, 1]
    assert packed["n_views"] == 5 + 1
    assert len(packed["sample_starts"]) == 3
    ids = packed["input_ids"]
    # Each image offset points at its first placeholder (after the first tile marker).
    for off in packed["image_offsets"]:
        assert ids[off] == P and (off == 0 or ids[off - 1] != P)
    assert packed["image_offsets"][0] == 1
    assert ids.count(P) == packed["n_views"] * 4
    assert len(ids) == len(packed["loss_mask"]) == PCFG["seq_len"]
    assert not any(m for i, m in zip(ids, packed["loss_mask"]) if i == P)


# ---------------------------------------------------------------------------
# Loader and model: a tiny forward and backward on CPU
# ---------------------------------------------------------------------------

TINY_VISION = VisionConfig(
    image_size=32, patch_size=8, hidden_size=32, num_layers=1, num_heads=2, mlp_size=64
)  # 16 patches -> 4 image tokens per view
TINY_LM = LMConfig(
    vocab_size=128, hidden_size=24, num_layers=2, num_heads=4, num_kv_heads=2, mlp_size=48
)


def loader_row(packed: dict, images: dict) -> dict:
    """What PackedLanceDataset.__getitems__ returns for one packed row."""
    grids = load.row_grids(packed)
    return {
        "input_ids": packed["input_ids"],
        "loss_mask": packed["loss_mask"],
        "sample_starts": packed["sample_starts"],
        "image_offsets": packed["image_offsets"],
        "images": [
            v
            for k, g in zip(packed["image_sha256"], grids)
            for v in load.decode_views(images[k], g, 32)
        ],
    }


def png(seed: int, size=(64, 48)) -> bytes:
    import io

    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (*size[::-1], 3), dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_tiny_vlm_trains_on_tiled_and_text_only_rows():
    torch.manual_seed(0)
    tok = WordTokenizer()
    rows_a = [stage_row("doc", "docs", "d", width=64, height=48),
              stage_row("chat", "text", sha256=None)]  # fmt: skip
    rows_b = [stage_row("photo", "coco", "p"), stage_row("doc2", "docs", "e", width=96, height=32)]
    images = {"d": png(0), "p": png(1), "e": png(2, size=(96, 32))}
    batch_rows = [
        loader_row(pack.pack_bin(pack.build_samples(r, tok, PCFG), 0, PCFG), images)
        for r in (rows_a, rows_b)
    ]
    batch = load.collate(batch_rows)
    # doc: 2 x 2 + global = 5 views; photo 1; doc2 (96 x 32 -> 1 x 3) + global = 4
    assert batch["images"].shape == (10, 3, 32, 32)
    load.check_batch(batch, image_tokens=4, image_token_id=P)

    model = VLM(TINY_VISION, TINY_LM, train_connector=True, train_lm=True)
    _, loss = model(**to_model_inputs(batch, torch.device("cpu")))
    assert torch.isfinite(loss)
    loss.backward()
    assert model.connector.fc1.weight.grad.abs().sum() > 0
    assert model.lm.embed.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.vision.parameters())  # frozen


def test_text_only_batch_runs_without_the_encoder():
    torch.manual_seed(0)
    samples = pack.build_samples([stage_row("chat", "text", sha256=None)], WordTokenizer(), PCFG)
    batch = load.collate([loader_row(pack.pack_bin(samples, 0, PCFG), {})])
    assert batch["images"].shape[0] == 0
    model = VLM(TINY_VISION, TINY_LM, train_connector=True, train_lm=True)
    _, loss = model(**to_model_inputs(batch, torch.device("cpu")))
    loss.backward()
    assert torch.isfinite(loss) and model.lm.embed.weight.grad is not None


def test_eval_tiled_generate_matches_unbatched(monkeypatch):
    # Items with different grids in one batch: views are concatenated in item
    # order, and each row's answer equals its answer alone.
    from eval import track_b_eval as ev

    torch.manual_seed(0)
    model = VLM(TINY_VISION, TINY_LM).eval()
    cfg = {"pack": PCFG, "load": {"image_size": 32}}
    tok = WordTokenizer()
    tok.decode = lambda ids: " ".join(map(str, ids))
    monkeypatch.setattr(ev.pack, "encode", lambda t, text: tok(text)["input_ids"])
    items = [
        {"question": "q one", "image": png(0, (64, 64)), "tiled": True},  # 2 x 2
        {"question": "q", "image": png(1, (32, 32)), "tiled": True},  # 1 x 1
        {"question": "q two", "image": png(2, (96, 32)), "tiled": False},  # single view
    ]
    _, views = ev.item_inputs(items[0], tok, cfg)
    assert views.shape == (5, 3, 32, 32)
    batch = ev.generate(model, tok, cfg, torch.device("cpu"), items, max_new=4)
    single = [ev.generate(model, tok, cfg, torch.device("cpu"), [it], max_new=4)[0] for it in items]
    assert batch == single
