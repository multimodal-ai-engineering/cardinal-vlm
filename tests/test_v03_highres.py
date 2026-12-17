"""v0.3 high resolution: 4x4 pixel shuffle, the tile budget, marker token math,
top-N encoder unfreezing with its own lr, area-capped storage, and a tiny
CPU forward/backward through the v0.3 path. No network; random weights."""

import io
import math

import pytest
import torch
import yaml
from PIL import Image

from model import tiling
from model.connector import Connector, pixel_shuffle
from model.lm import LMConfig
from model.vision import VisionConfig
from model.vlm import IMAGE_TOKEN_ID, VLM, image_tokens
from pipeline.common import normalize_image
from train.train import check_image_tokens, lr_at, make_optimizer, set_lr

P = IMAGE_TOKEN_ID
TINY_LM = LMConfig(
    vocab_size=50, hidden_size=24, num_layers=2, num_heads=4, num_kv_heads=2, mlp_size=48
)
# The v0.3 geometry at toy width: a 32 x 32 patch grid (512 / 16), scale 4.
V03_GRID_VISION = VisionConfig(
    image_size=64, patch_size=2, hidden_size=8, num_layers=3, num_heads=2, mlp_size=16
)


# ---------------------------------------------------------------------------
# Pixel shuffle 4 and the connector
# ---------------------------------------------------------------------------


def test_pixel_shuffle_4_shapes_and_order():
    x = torch.arange(1024, dtype=torch.float32).reshape(1, 1024, 1)  # patch index as feature
    out = pixel_shuffle(x, 4)
    assert out.shape == (1, 64, 16)
    # Token (r, c) of the 8 x 8 grid holds patches (4r + i, 4c + j), row by row.
    r, c = 2, 5
    expected = [(4 * r + i) * 32 + (4 * c + j) for i in range(4) for j in range(4)]
    assert out[0, r * 8 + c].tolist() == expected


def test_pixel_shuffle_4_needs_divisible_grid():
    with pytest.raises(AssertionError):
        pixel_shuffle(torch.zeros(1, 196, 4), 4)  # 14 x 14 is not divisible by 4


def test_connector_dims_follow_the_configs():
    conn = Connector(vision_size=768, lm_size=960, scale=4)
    assert conn.fc1.in_features == 768 * 16
    out = conn(torch.zeros(2, 1024, 768))
    assert out.shape == (2, 64, 960)
    assert image_tokens(VisionConfig(image_size=512), 4) == 64
    assert image_tokens(VisionConfig(image_size=224), 2) == 49


# ---------------------------------------------------------------------------
# Tile budget and markers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "size, grid",
    [
        ((512, 384), (1, 1)),  # a stage-2 photo-sized image: one 512 view
        ((600, 600), (1, 1)),  # 17% too long per side: shrink, no extra tile
        ((672, 672), (2, 2)),  # a v0.2 stored page: upscale rather than lose 24%
        ((1025, 1025), (2, 2)),  # DocLayNet page at native size
        ((1536, 1536), (3, 3)),
        ((4000, 3000), (3, 3)),  # a phone scan shrinks to the budget: 3 x 3, not 2 x 4
        ((1100, 1500), (3, 2)),  # portrait page
        ((600, 3000), (6, 1)),  # tall table: 6 tiles in one column
        ((5000, 500), (1, 9)),  # very wide strip: the whole budget in one row
        ((100, 40), (1, 1)),
    ],
)
def test_choose_grid_budget(size, grid):
    assert tiling.choose_grid_budget(*size, tile=512, max_tiles=9) == grid


@pytest.mark.parametrize(
    "w, h", [(w, h) for w in (90, 700, 1500, 3100, 9000) for h in (90, 900, 4000)]
)
def test_budget_is_never_exceeded(w, h):
    rows, cols = tiling.choose_grid_budget(w, h, tile=512, max_tiles=9)
    assert 1 <= rows * cols <= 9


def test_grid_for_keeps_v02_rule():
    v02 = {"tile_size": 224, "max_grid": 3, "max_side": 672}
    v03 = {"tile_size": 512, "max_tiles": 9, "slack": 0.2}
    assert tiling.grid_for(1700, 2200, v02) == tiling.choose_grid(1700, 2200, 224, 3, 672)
    assert tiling.grid_for(600, 3000, v03) == (6, 1)


def char_encode(text: str) -> list[int]:
    return [ord(c) % 50 for c in text]  # one token per character, enough for counting


@pytest.mark.parametrize("grid", [(1, 1), (3, 3), (1, 9), (6, 1), (2, 3)])
def test_marker_and_placeholder_counts_at_64_tokens(grid):
    ids, is_marker = tiling.image_token_ids(grid, char_encode, 64, P)
    views = tiling.view_count(grid)
    assert ids.count(P) == 64 * views
    assert sum(is_marker) == len(ids) - 64 * views
    rows, cols = grid
    if views > 1:
        markers = sum(
            len(f"<row_{r}_col_{c}>") for r in range(1, rows + 1) for c in range(1, cols + 1)
        )
        assert sum(is_marker) == markers + rows + len(tiling.GLOBAL_MARKER)


def test_cut_views_non_square_grid():
    views = tiling.cut_views(Image.new("RGB", (120, 900)), (6, 1), tile=16)
    assert len(views) == 7 and all(v.size == (16, 16) for v in views)


# ---------------------------------------------------------------------------
# Top-N unfreezing and the vision lr
# ---------------------------------------------------------------------------


def test_top_layers_only_require_grad():
    model = VLM(V03_GRID_VISION, TINY_LM, train_lm=True, connector_scale=4, vision_top_layers=2)
    blocks = model.vision.blocks
    assert not any(p.requires_grad for p in blocks[0].parameters())
    assert all(p.requires_grad for b in blocks[1:] for p in b.parameters())
    assert all(p.requires_grad for p in model.vision.post_norm.parameters())
    assert not model.vision.embed.position.requires_grad
    assert not any(p.requires_grad for p in model.vision.embed.proj.parameters())


def test_frozen_by_default():
    model = VLM(V03_GRID_VISION, TINY_LM, connector_scale=4)
    assert not any(p.requires_grad for p in model.vision.parameters())


def test_param_groups_get_scaled_lr():
    model = VLM(V03_GRID_VISION, TINY_LM, train_lm=True, connector_scale=4, vision_top_layers=1)
    tcfg = {"lr": 1e-4, "min_lr": 1e-5, "warmup_steps": 1, "steps": 10, "weight_decay": 0.1,
            "betas": [0.9, 0.999]}  # fmt: skip
    opt = make_optimizer(model, tcfg, vision_lr_scale=0.1)
    set_lr(opt, lr_at(3, tcfg))
    vision_ids = {id(p) for p in model.vision.parameters() if p.requires_grad}
    seen = set()
    for group in opt.param_groups:
        ids = {id(p) for p in group["params"]}
        is_vision = ids <= vision_ids
        assert is_vision or not ids & vision_ids  # a group is all vision or no vision
        expected = lr_at(3, tcfg) * (0.1 if is_vision else 1.0)
        assert math.isclose(group["lr"], expected)
        assert group["weight_decay"] == (0.1 if all(p.dim() >= 2 for p in group["params"]) else 0.0)
        seen |= ids
    assert seen == {id(p) for p in model.parameters() if p.requires_grad}


def test_tiny_v03_forward_backward_updates_top_layer_only():
    torch.manual_seed(0)
    model = VLM(V03_GRID_VISION, TINY_LM, train_lm=True, connector_scale=4, vision_top_layers=1)
    k = model.image_tokens
    assert k == 64
    grid = (1, 2)
    image_ids, _ = tiling.image_token_ids(grid, char_encode, k, P)
    ids = torch.tensor([image_ids + [5, 6, 7, 8]])
    views = torch.randn(tiling.view_count(grid), 3, 64, 64)
    loss_mask = torch.zeros_like(ids)
    loss_mask[0, -3:] = 1
    bottom = model.vision.blocks[0].mlp.fc1.weight.clone()
    top = model.vision.blocks[-1].mlp.fc1.weight.clone()
    opt = make_optimizer(model, {"lr": 1e-2, "weight_decay": 0.0, "betas": [0.9, 0.999]}, 0.5)
    _, loss = model(ids, views, loss_mask=loss_mask)
    loss.backward()
    opt.step()
    assert torch.equal(model.vision.blocks[0].mlp.fc1.weight, bottom)
    assert not torch.equal(model.vision.blocks[-1].mlp.fc1.weight, top)
    # A text-only batch still works: zero views, zero image tokens.
    logits, _ = model(torch.tensor([[5, 6, 7]]), torch.zeros(0, 3, 64, 64))
    assert logits.shape == (1, 3, 50)


# ---------------------------------------------------------------------------
# Configs and storage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ["stage1", "stage2", "stage3", "stage3b"])
def test_v03_configs_are_consistent(stage):
    with open(f"configs/track_b_v03_{stage}.yaml") as f:
        cfg = yaml.safe_load(f)
    check_image_tokens(cfg)  # 64 tokens, 512 views, tile size = view size
    assert cfg["model"]["vision"]["image_size"] == 512
    if stage == "stage1":
        assert not cfg["model"]["trainable"].get("vision_top_layers")


def test_normalize_image_caps_area_and_keeps_tall_tables():
    def jpeg(w, h):
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (200, 200, 200)).save(buf, format="JPEG")
        return buf.getvalue()

    budget = 9 * 512 * 512
    tall, _, _ = normalize_image(jpeg(600, 3000), 4608, 90, budget)
    assert Image.open(io.BytesIO(tall)).size == (600, 3000)  # under the budget: kept
    scan, _, _ = normalize_image(jpeg(4000, 3000), 4608, 90, budget)
    w, h = Image.open(io.BytesIO(scan)).size
    assert w * h <= budget and abs(w / h - 4 / 3) < 0.01


# ---------------------------------------------------------------------------
# Encoder gradient checkpointing (all blocks training)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("top_layers", [0, 2])
def test_vision_checkpointing_gives_the_same_gradients(top_layers):
    """Recomputing encoder blocks in backward changes memory, not the math."""
    from model.vision import VisionEncoder

    torch.manual_seed(0)
    enc = VisionEncoder(V03_GRID_VISION)
    if top_layers:  # lower blocks frozen, as with vision_top_layers
        for block in enc.blocks[:-top_layers]:
            block.requires_grad_(False)
    enc.train()
    images = torch.randn(2, 3, 64, 64)

    grads = []
    for recompute in (False, True):
        enc.zero_grad()
        enc.gradient_checkpointing = recompute
        enc(images).square().mean().backward()
        grads.append({n: p.grad.clone() for n, p in enc.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys() and grads[0]
    for name in grads[0]:
        torch.testing.assert_close(grads[0][name], grads[1][name])
