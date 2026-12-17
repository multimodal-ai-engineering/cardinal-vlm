"""Connector: vision patch features -> LM input embeddings. Read top to bottom.

    patch features (B, 196, 768)    14 x 14 grid from the vision encoder
      -> pixel_shuffle(2)           (B, 49, 3072)   each 2x2 neighborhood becomes one token
      -> Linear 3072 -> 960         (B, 49, 960)    into the LM width (SmolLM2-360M)
      -> GELU
      -> Linear 960 -> 960          (B, 49, 960)    49 image tokens the LM reads like words

Why pixel shuffle: the LM's cost grows with sequence length, and 196 image tokens
would fill 38% of a 512-token training row. Stacking each 2x2 block of patches
into one wider vector cuts the count by 4 and loses no information; the MLP then
learns how to mix the four patches.

v0.3 (512 px views) uses scale 4 on a 32 x 32 grid:

    patch features (B, 1024, 768)   32 x 32 grid
      -> pixel_shuffle(4)           (B, 64, 12288)  each 4x4 neighborhood becomes one token
      -> Linear 12288 -> D          (B, 64, D)      D = the LM width, from the LM config
      -> GELU, Linear D -> D        (B, 64, D)

Why 4 and not 2: scale 2 would give 256 tokens per view, and a 3 x 3 page
would cost 2,560 tokens before any text. Scale 4 keeps a view at 64 tokens,
close to v0.2's 49, so the extra resolution costs encoder compute, not LM
sequence length. Each token now summarizes a 64 x 64 px area (16 patches);
the wider first Linear (12288 inputs) is where the connector learns to keep
the fine detail of those 16 patches.

Ordering note: Idefics3/SmolVLM's `pixel_shuffle` reshapes in a different axis
order, so its channels interleave differently. Ours keeps the four patches of a
2x2 block contiguous, in reading order (top-left, top-right, bottom-left,
bottom-right). The connector is trained from scratch, so only consistency matters.
"""

import math

import torch
from torch import nn


def pixel_shuffle(x: torch.Tensor, scale: int = 2) -> torch.Tensor:
    """(B, N, D) -> (B, N / scale**2, D * scale**2), merging scale x scale neighborhoods.

    Output token (r, c) of the 7 x 7 grid holds patches (2r, 2c), (2r, 2c+1),
    (2r+1, 2c), (2r+1, 2c+1) of the 14 x 14 grid, concatenated in that order.
    With scale 4 on a 32 x 32 grid: token (r, c) of the 8 x 8 grid holds the 16
    patches (4r + i, 4c + j), i and j from 0 to 3, row by row.
    """
    B, N, D = x.shape
    side = math.isqrt(N)  # 14
    assert side * side == N and side % scale == 0, "need a square grid divisible by scale"
    s = scale
    # (B, 14, 14, D): back to the 2D grid patchify flattened row by row
    x = x.reshape(B, side, side, D)
    # (B, 7, 2, 7, 2, D): split rows and columns into (which block, offset inside it)
    x = x.reshape(B, side // s, s, side // s, s, D)
    # (B, 7, 7, 2, 2, D): block indices first, then the 2x2 offsets inside the block
    x = x.permute(0, 1, 3, 2, 4, 5)
    # (B, 49, 4 * D): one token per block, its four patches side by side
    return x.reshape(B, (side // s) ** 2, s * s * D)


class Connector(nn.Module):
    def __init__(self, vision_size: int = 768, lm_size: int = 960, scale: int = 2):
        super().__init__()
        self.scale = scale
        self.fc1 = nn.Linear(vision_size * scale * scale, lm_size)
        self.fc2 = nn.Linear(lm_size, lm_size)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = pixel_shuffle(features, self.scale)  # (B, 196, 768) -> (B, 49, 3072)
        x = nn.functional.gelu(self.fc1(x))  # (B, 49, 960)
        return self.fc2(x)  # (B, 49, 960)
