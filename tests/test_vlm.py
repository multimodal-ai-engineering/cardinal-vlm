"""VLM wiring: image splicing, the answer-only loss mask, freeze flags, packed rows."""

import torch

from model.lm import LanguageModel, LMConfig, packed_mask_and_positions
from model.vision import VisionConfig
from model.vlm import IMAGE_TOKEN_ID, VLM, masked_next_token_loss, splice_images

P = IMAGE_TOKEN_ID
TINY_VISION = VisionConfig(
    image_size=32, patch_size=8, hidden_size=32, num_layers=1, num_heads=2, mlp_size=64
)  # 16 patches -> 4 image tokens
TINY_LM = LMConfig(
    vocab_size=50, hidden_size=24, num_layers=2, num_heads=4, num_kv_heads=2, mlp_size=48
)


def test_splice_fills_placeholders_in_reading_order():
    # Row 0 holds two packed samples (two images), row 1 holds one.
    ids = torch.tensor([[P, P, 5, P, P, 6], [7, P, P, 8, 9, 9]])
    text = torch.zeros(2, 6, 3)
    images = torch.tensor([[[1.0] * 3, [2.0] * 3], [[3.0] * 3, [4.0] * 3], [[5.0] * 3, [6.0] * 3]])
    out = splice_images(text, ids, images)  # images: (3 images, 2 tokens each, D=3)
    assert out[..., 0].tolist() == [[1, 2, 0, 3, 4, 0], [0, 5, 6, 0, 0, 0]]


def test_loss_counts_answer_tokens_only():
    torch.manual_seed(0)
    # [img img] Q Q A A eos pad: targets that count are the two A tokens and eos.
    ids = torch.tensor([[P, P, 11, 12, 21, 22, 0, 3]])
    loss_mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 0]])
    logits = torch.randn(1, 8, 50, requires_grad=True)

    loss = masked_next_token_loss(logits, ids, loss_mask)
    # By hand: logits at t predict token t+1. Answer targets sit at 4, 5, 6.
    expected = torch.nn.functional.cross_entropy(logits[0, [3, 4, 5]], ids[0, [4, 5, 6]])
    assert torch.allclose(loss, expected)

    # No gradient reaches predictions of image, prompt or padding tokens.
    loss.backward()
    has_grad = logits.grad[0].abs().sum(-1) > 0
    assert has_grad.tolist() == [False, False, False, True, True, True, False, False]


def test_vlm_forward_and_freeze_flags():
    torch.manual_seed(0)
    model = VLM(TINY_VISION, TINY_LM)  # defaults: train the connector only
    assert not any(p.requires_grad for p in model.vision.parameters())
    assert not any(p.requires_grad for p in model.lm.parameters())
    assert all(p.requires_grad for p in model.connector.parameters())

    ids = torch.tensor([[P, P, P, P, 11, 12, 21, 0]])
    loss_mask = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1]])
    logits, loss = model(ids, torch.randn(1, 3, 32, 32), loss_mask)
    assert logits.shape == (1, 8, 50)
    loss.backward()
    assert model.connector.fc1.weight.grad is not None
    assert model.lm.embed.weight.grad is None


def test_packed_row_equals_separate_rows():
    torch.manual_seed(0)
    lm = LanguageModel(TINY_LM).eval()
    a, b = torch.randint(0, 50, (1, 5)), torch.randint(0, 50, (1, 7))
    mask, positions = packed_mask_and_positions([[0, 5]], 12)
    with torch.no_grad():
        packed = lm(input_ids=torch.cat([a, b], dim=1), mask=mask, position_ids=positions)
        alone_a, alone_b = lm(input_ids=a), lm(input_ids=b)
    assert (packed[:, :5] - alone_a).abs().max() < 1e-5
    assert (packed[:, 5:] - alone_b).abs().max() < 1e-5


def test_gradient_checkpointing_gives_the_same_gradients():
    # Stage 1 case: the LM is frozen and the gradient flows only through its
    # inputs (to the connector). Recomputing blocks in backward must not change it.
    torch.manual_seed(0)
    lm = LanguageModel(TINY_LM)
    for p in lm.parameters():
        p.requires_grad_(False)
    x = torch.randn(2, 6, TINY_LM.hidden_size)
    grads = []
    for recompute in (False, True):
        lm.gradient_checkpointing = recompute
        lm.train()
        inputs = x.clone().requires_grad_(True)
        lm(inputs_embeds=inputs).sum().backward()
        grads.append(inputs.grad)
    assert torch.allclose(grads[0], grads[1], atol=1e-6)
