"""Language model: a decoder-only transformer matching SmolLM2. Read top to bottom.

    token ids (B, T)
      -> token embedding          (B, T, 960)    or pass inputs_embeds (the VLM does)
      -> 32 x DecoderBlock        (B, T, 960)    RMSNorm -> GQA attention with RoPE -> +
                                                 RMSNorm -> SwiGLU MLP -> +
      -> final RMSNorm            (B, T, 960)
      -> tied LM head             (B, T, 49152)  logits = h @ embedding.T

SmolLM2 uses the Llama architecture (`architectures: LlamaForCausalLM`).
Reference source, transformers 5.24.1:
    transformers/models/llama/modeling_llama.py
    transformers/models/llama/configuration_llama.py
and the Hub configs of HuggingFaceTB/SmolLM2-360M and -135M (pinned in loaders.py).
Weights load through model/loaders.py:load_lm.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .attention import attention, causal_mask, merge_heads, sdpa_attention, split_heads


@dataclass
class LMConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    mlp_size: int
    # SmolLM2 config.json: rms_norm_eps 1e-5. LlamaRMSNorm's own default is 1e-6,
    # so the value must come from the config, not the class default.
    rms_norm_eps: float = 1e-5
    # SmolLM2 config.json: rope_theta 100000 (Llama 2 used 10000). A larger base
    # makes the slowest rotation slower, which suits the 8192-token context.
    rope_theta: float = 100000.0
    # Ablation switch for Unit 3. Pretrained SmolLM2 weights need RoPE on.
    use_rope: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


# Values copied from each model's config.json at the pinned revision.
SMOLLM2_360M = LMConfig(
    vocab_size=49152, hidden_size=960, num_layers=32, num_heads=15, num_kv_heads=5, mlp_size=2560
)
SMOLLM2_135M = LMConfig(
    vocab_size=49152, hidden_size=576, num_layers=30, num_heads=9, num_kv_heads=3, mlp_size=1536
)


class RMSNorm(nn.Module):
    """Scale each vector to unit root-mean-square, then by a learned gain.

    Cheaper than LayerNorm: no mean subtraction and no bias. Computed in fp32
    because squaring bf16 values loses precision (LlamaRMSNorm does the same).
    """

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(x.dtype)


def rope_cos_sin(position_ids: torch.Tensor, head_dim: int, theta: float):
    """Rotation angles for each position: cos and sin of shape (B, T, head_dim).

    Pair i of a head rotates at frequency theta^(-2i / head_dim): fast for the
    first pairs, slow for the last. Matches LlamaRotaryEmbedding (default rope type).
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = position_ids[..., None].float() * inv_freq.to(position_ids.device)  # (B, T, d/2)
    # Duplicate, not interleave: HF pairs dim i with dim i + d/2 (see rotate_half).
    angles = torch.cat([angles, angles], dim=-1)  # (B, T, d)
    return angles.cos(), angles.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """(x1, x2) -> (-x2, x1), where x1 and x2 are the two halves of the last dim.

    This is the "half split" RoPE convention of modeling_llama.py:rotate_half.
    The original RoPE paper rotates adjacent pairs (0,1), (2,3), ... instead.
    Both are valid, but weights trained with one only work with that one, and
    SmolLM2's config says `rope_interleaved: false`, i.e. the half split.
    """
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate q or k (B, H, T, d) by each position's angle.

    After rotation, q_m . k_n depends only on m - n, so attention sees relative
    position without any position embedding added to the residual stream.
    """
    cos, sin = cos[:, None], sin[:, None]  # (B, 1, T, d): same angles for every head
    return x * cos + rotate_half(x) * sin


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """(B, kv_heads, T, d) -> (B, kv_heads * n_rep, T, d).

    Grouped-query attention: query heads 0..n_rep-1 share kv head 0, the next
    n_rep share kv head 1, and so on (modeling_llama.py:repeat_kv). Copies are
    adjacent, which is what repeat_interleave on dim 1 gives.
    """
    return x.repeat_interleave(n_rep, dim=1)


class LMAttention(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        d, hd = cfg.hidden_size, cfg.head_dim
        # Llama projections have no bias (attention_bias: false).
        self.q = nn.Linear(d, cfg.num_heads * hd, bias=False)  # 960 -> 15 * 64
        # GQA: fewer k/v heads shrink the KV cache by num_heads / num_kv_heads (3x here).
        self.k = nn.Linear(d, cfg.num_kv_heads * hd, bias=False)  # 960 -> 5 * 64
        self.v = nn.Linear(d, cfg.num_kv_heads * hd, bias=False)
        self.out = nn.Linear(cfg.num_heads * hd, d, bias=False)

    def forward(self, x, cos, sin, mask, use_sdpa=False):
        cfg = self.cfg
        q = split_heads(self.q(x), cfg.num_heads)  # (B, 15, T, 64)
        k = split_heads(self.k(x), cfg.num_kv_heads)  # (B, 5, T, 64)
        v = split_heads(self.v(x), cfg.num_kv_heads)
        # RoPE goes on q and k only: it changes which tokens match, not what they carry.
        if cfg.use_rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        n_rep = cfg.num_heads // cfg.num_kv_heads
        k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)  # (B, 15, T, 64)
        attend = sdpa_attention if use_sdpa else attention
        h, _ = attend(q, k, v, mask)  # (B, 15, T, 64)
        return self.out(merge_heads(h))  # (B, T, 960)


class SwiGLU(nn.Module):
    """down(silu(gate(x)) * up(x)). The gate decides, per feature, how much of `up` passes."""

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.hidden_size, cfg.mlp_size, bias=False)
        self.up = nn.Linear(cfg.hidden_size, cfg.mlp_size, bias=False)
        self.down = nn.Linear(cfg.mlp_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(nn.functional.silu(self.gate(x)) * self.up(x))


class DecoderBlock(nn.Module):
    """Pre-norm block (LlamaDecoderLayer): x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = LMAttention(cfg)
        self.norm2 = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, mask, use_sdpa=False):
        x = x + self.attn(self.norm1(x), cos, sin, mask, use_sdpa)
        x = x + self.mlp(self.norm2(x))
        return x


class LanguageModel(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        # Gradient checkpointing: keep only each block's input during the forward
        # pass and recompute the block in backward. About one extra forward of
        # compute for a large cut in activation memory. Off by default; the
        # trainer turns it on from the config.
        self.gradient_checkpointing = False
        # No separate LM head: SmolLM2 has tie_word_embeddings: true, so the
        # output projection is the embedding matrix (LlamaForCausalLM
        # _tied_weights_keys). That saves 49152 * 960 = 47M parameters.

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_sdpa: bool = False,
    ) -> torch.Tensor:
        """Returns logits (B, T, vocab).

        Give exactly one of input_ids (B, T) or inputs_embeds (B, T, hidden).
        mask: bool, True = may attend; (T, T) or (B, T, T). Default: causal.
        position_ids: (B, T). Default: 0..T-1. Packed rows pass both from
        `packed_mask_and_positions` so samples in one row stay independent.
        """
        assert (input_ids is None) != (inputs_embeds is None), "give input_ids or inputs_embeds"
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        B, T, _ = x.shape
        if position_ids is None:
            position_ids = torch.arange(T, device=x.device).expand(B, T)
        if mask is None:
            mask = causal_mask(T, device=x.device)
        if mask.dim() == 3:
            mask = mask[:, None]  # (B, 1, T, T): same mask for every head
        cos, sin = rope_cos_sin(position_ids, self.cfg.head_dim, self.cfg.rope_theta)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for block in self.blocks:
            if recompute:
                # use_reentrant=False is the variant PyTorch recommends; it also
                # works when the block's own weights are frozen (stage 1) and the
                # gradient only flows through x to the connector.
                x = checkpoint(block, x, cos, sin, mask, use_sdpa, use_reentrant=False)
            else:
                x = block(x, cos, sin, mask, use_sdpa)
        x = self.final_norm(x)
        return x @ self.embed.weight.T  # tied head


def packed_mask_and_positions(sample_starts: list[list[int]], seq_len: int, device=None):
    """Attention mask and positions for rows that pack several samples (pipeline/pack.py).

    Without this, a token in sample 2 could attend to sample 1 of the same row,
    and RoPE positions would keep counting across samples. Returns
    mask (B, T, T) bool, block-diagonal and causal, and position_ids (B, T)
    that restart at 0 at each sample start. Trailing padding joins the last
    sample's block. It comes after every real token, so the causal mask hides it
    from them, and its loss mask is 0.
    """
    B = len(sample_starts)
    segment = torch.zeros(B, seq_len, dtype=torch.long, device=device)
    position_ids = torch.zeros(B, seq_len, dtype=torch.long, device=device)
    for b, starts in enumerate(sample_starts):
        for start in starts[1:]:
            segment[b, start:] += 1
        for start in starts:
            position_ids[b, start:] = torch.arange(seq_len - start, device=device)
    same_sample = segment[:, :, None] == segment[:, None, :]  # (B, T, T)
    return same_sample & causal_mask(seq_len, device=device), position_ids
