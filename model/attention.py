"""Scaled dot-product attention, written out step by step.

Used by the vision encoder (no mask: every patch may see every patch) and by
the language model (causal mask: a token may only see itself and earlier tokens).
Later units add multiple heads, RoPE and grouped-query attention on top of this.
"""

import math

import torch


def causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """True where attention is allowed: position i may look at positions j <= i."""
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def attention(q, k, v, mask=None):
    """q, k, v: (..., seq, d). mask: (seq, seq) bool, True = allowed.

    Returns (output, weights). Weights are returned so we can plot them.
    """
    d = q.shape[-1]
    # Divide by sqrt(d) so score variance stays near 1 as d grows; without it
    # softmax saturates and gradients vanish.
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    if mask is not None:
        # -inf becomes exactly 0 after softmax, so masked tokens contribute nothing.
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


def sdpa_attention(q, k, v, mask=None):
    """Same inputs and mask convention as `attention`, computed by PyTorch's fused kernel.

    Used for training speed. It returns no weights because the fused kernel never
    materializes the (seq, seq) matrix, which is where the speed and memory win comes
    from. A bool mask means the same thing in both: True = allowed.
    tests/test_attention_sdpa.py checks that the two paths agree.
    """
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask), None


def split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    """(B, T, H * d) -> (B, H, T, d). Each head attends on its own d-sized slice."""
    B, T, _ = x.shape
    return x.reshape(B, T, num_heads, -1).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """(B, H, T, d) -> (B, T, H * d). Inverse of split_heads."""
    B, H, T, d = x.shape
    return x.transpose(1, 2).reshape(B, T, H * d)
