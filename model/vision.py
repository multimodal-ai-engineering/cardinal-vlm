"""Vision encoder: a SigLIP-compatible ViT. Read top to bottom.

    image (B, 3, 224, 224)
      -> patchify + linear      (B, 196, 768)   one token per 16x16 patch
      -> + position embedding   (B, 196, 768)   learned, one vector per grid cell
      -> 12 x VisionBlock       (B, 196, 768)   pre-LayerNorm attention + MLP
      -> post LayerNorm         (B, 196, 768)   these patch features feed the VLM
      -> AttentionPoolHead      (B, 768)        optional; only for the equivalence test

Matches google/siglip2-base-patch16-224, which is `model_type: siglip` (the plain
ViT shared with SigLIP 1). Reference source, transformers 5.24.1:
    transformers/models/siglip/modeling_siglip.py
    transformers/models/siglip/configuration_siglip.py
Weights load through model/loaders.py:load_vision.

v0.3 uses google/siglip2-base-patch16-512 with `image_size: 512`: the same
blocks, a 32 x 32 patch grid (1024 tokens per view) and a (1024, 768)
position table, which that checkpoint stores as is. Nothing else changes.
Attention cost per view grows with tokens squared (5.2x the tokens, ~27x
the attention scores), so the 512 encoder runs with use_sdpa=True in training.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .attention import attention, merge_heads, sdpa_attention, split_heads


@dataclass
class VisionConfig:
    # Defaults are SiglipVisionConfig's defaults. The siglip2-base-patch16-224
    # config.json sets no vision fields, so these defaults are the real model.
    # The 512 checkpoint sets only image_size (config.json, rev a89f5c50).
    image_size: int = 224
    patch_size: int = 16
    num_channels: int = 3
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    mlp_size: int = 3072
    # configuration_siglip.py: layer_norm_eps = 1e-6 (PyTorch's default is 1e-5).
    layer_norm_eps: float = 1e-6
    # The pooling head is only used to compare against HF's pooled output.
    use_head: bool = False

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Cut images into non-overlapping square patches and flatten each one.

    images: (B, C, H, W) -> patches: (B, num_patches, C * patch_size * patch_size)
    Patches are ordered row by row, left to right, so token i sits at
    row i // (W / P), column i % (W / P). Position information is otherwise lost,
    which is why ViTs add position embeddings.
    """
    B, C, H, W = images.shape
    P = patch_size
    assert H % P == 0 and W % P == 0, "image size must be divisible by patch size"
    # (B, C, H/P, P, W/P, P): split each spatial axis into (which patch, offset inside it)
    x = images.reshape(B, C, H // P, P, W // P, P)
    # (B, H/P, W/P, C, P, P): bring the two "which patch" axes to the front
    x = x.permute(0, 2, 4, 1, 3, 5)
    # (B, num_patches, C*P*P): one row per patch
    return x.reshape(B, (H // P) * (W // P), C * P * P)


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    # SigLIP uses hidden_act "gelu_pytorch_tanh" (configuration_siglip.py), the tanh
    # approximation. Exact GELU differs by up to ~1e-3 per activation, which would
    # break the 1e-5 equivalence test after 12 layers.
    return nn.functional.gelu(x, approximate="tanh")


class PatchEmbedding(nn.Module):
    """Patches -> tokens, plus a learned position vector per patch."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.patch_size = cfg.patch_size
        patch_dim = cfg.num_channels * cfg.patch_size**2  # 3 * 16 * 16 = 768
        # HF uses a Conv2d with kernel = stride = 16. On non-overlapping patches
        # that is the same as a Linear on patchify's output; the loader reshapes
        # the conv kernel (768, 3, 16, 16) to (768, 768) in patchify's C, P, P order.
        # The two sum the 768 products in a different order, so outputs differ by
        # ~5e-6. The 12 blocks after this match HF bit for bit, but SigLIP's
        # residual stream grows to values near 700 from block 5 on, and that small
        # gap reaches ~1e-3 in the final features (relative ~3e-5). Measured in
        # tests/test_model_equivalence_real.py.
        self.proj = nn.Linear(patch_dim, cfg.hidden_size)
        # Learned absolute positions, one per grid cell (SiglipVisionEmbeddings).
        # No CLS token: SigLIP pools with an attention head instead.
        self.position = nn.Parameter(torch.zeros(cfg.num_patches, cfg.hidden_size))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        patches = patchify(images, self.patch_size)  # (B, 196, 768) raw pixels
        return self.proj(patches) + self.position  # (B, 196, 768) tokens


class VisionAttention(nn.Module):
    """Multi-head self-attention. No mask: every patch sees every patch."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.num_heads = cfg.num_heads
        d = cfg.hidden_size
        # SigLIP's projections all have biases (SiglipAttention).
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, use_sdpa: bool = False) -> torch.Tensor:
        q = split_heads(self.q(x), self.num_heads)  # (B, 12, 196, 64)
        k = split_heads(self.k(x), self.num_heads)
        v = split_heads(self.v(x), self.num_heads)
        attend = sdpa_attention if use_sdpa else attention
        h, _ = attend(q, k, v)  # (B, 12, 196, 64)
        return self.out(merge_heads(h))  # (B, 196, 768)


class VisionMLP(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.mlp_size)
        self.fc2 = nn.Linear(cfg.mlp_size, cfg.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(gelu_tanh(self.fc1(x)))


class VisionBlock(nn.Module):
    """Pre-LayerNorm transformer block (SiglipEncoderLayer).

    Normalizing before each sublayer keeps the residual stream unnormalized, so
    gradients flow through the plain additions. This is why a final
    post-LayerNorm is needed after the last block.
    """

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.attn = VisionAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.mlp = VisionMLP(cfg)

    def forward(self, x: torch.Tensor, use_sdpa: bool = False) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), use_sdpa)
        x = x + self.mlp(self.norm2(x))
        return x


class AttentionPoolHead(nn.Module):
    """One learned query (the "probe") attends over all patches -> one vector per image.

    Matches SiglipMultiheadAttentionPoolingHead. HF uses nn.MultiheadAttention,
    which stores q, k, v as one packed `in_proj_weight`; we keep three Linears and
    the loader splits the packed matrix into thirds.
    Note the block shape differs from VisionBlock: the residual is taken after
    attention, and only the MLP is pre-normed.
    """

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.num_heads = cfg.num_heads
        d = cfg.hidden_size
        self.probe = nn.Parameter(torch.zeros(1, 1, d))
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d, eps=cfg.layer_norm_eps)
        self.mlp = VisionMLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probe = self.probe.expand(x.shape[0], -1, -1)  # (B, 1, 768)
        q = split_heads(self.q(probe), self.num_heads)  # (B, 12, 1, 64)
        k = split_heads(self.k(x), self.num_heads)  # (B, 12, 196, 64)
        v = split_heads(self.v(x), self.num_heads)
        h, _ = attention(q, k, v)  # (B, 12, 1, 64)
        h = self.out(merge_heads(h))  # (B, 1, 768)
        h = h + self.mlp(self.norm(h))
        return h[:, 0]  # (B, 768)


class VisionEncoder(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = PatchEmbedding(cfg)
        self.blocks = nn.ModuleList([VisionBlock(cfg) for _ in range(cfg.num_layers)])
        self.post_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.head = AttentionPoolHead(cfg) if cfg.use_head else None
        self.gradient_checkpointing = False

    def forward(self, images: torch.Tensor, use_sdpa: bool = False) -> torch.Tensor:
        """images (B, 3, 224, 224), normalized to [-1, 1] -> patch features (B, 196, 768)."""
        x = self.embed(images)
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for block in self.blocks:
            # Recompute only blocks that learn: a frozen block keeps no activations
            # for backward anyway. With all 12 blocks training on ~130 views of
            # 1024 patches, stored activations would not fit in 80 GB.
            trains = any(p.requires_grad for p in block.parameters())
            if recompute and trains:
                x = checkpoint(block, x, use_sdpa, use_reentrant=False)
            else:
                x = block(x, use_sdpa)
        return self.post_norm(x)

    def pool(self, features: torch.Tensor) -> torch.Tensor:
        """Patch features (B, 196, 768) -> one embedding per image (B, 768)."""
        assert self.head is not None, "build with VisionConfig(use_head=True)"
        return self.head(features)
