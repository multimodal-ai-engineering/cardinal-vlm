"""The fused SDPA path must give the same output as the explicit attention()."""

import pytest
import torch

from model.attention import attention, causal_mask, sdpa_attention
from model.lm import packed_mask_and_positions


@pytest.mark.parametrize(
    "mask_kind", ["none", "causal", "packed"], ids=["no-mask", "causal", "packed"]
)
def test_sdpa_matches_explicit(mask_kind):
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 3, 10, 16, generator=g) for _ in range(3))
    mask = {
        "none": None,
        "causal": causal_mask(10),
        "packed": packed_mask_and_positions([[0, 4], [0, 3, 7]], 10)[0][:, None],
    }[mask_kind]
    explicit, _ = attention(q, k, v, mask)
    fused, _ = sdpa_attention(q, k, v, mask)
    assert (explicit - fused).abs().max() < 1e-6
