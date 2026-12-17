"""Unit 1 experiment: patch size 16 vs 8 on 224x224 images. Tokens, time, and where the time goes."""

import os
import time

import torch
from torch import nn

from model.vision import patchify

D, LAYERS, HEADS, BATCH = 192, 4, 3, 16
device = os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")


def tiny_vit(patch_size: int) -> nn.Module:
    # Stand-in encoder. Our own attention blocks replace nn.TransformerEncoder in Units 2-3.
    layer = nn.TransformerEncoderLayer(D, HEADS, dim_feedforward=4 * D, batch_first=True)
    return nn.ModuleDict({
        "embed": nn.Linear(3 * patch_size * patch_size, D),
        "blocks": nn.TransformerEncoder(layer, LAYERS),
    })


def time_forward(patch_size: int, repeats: int = 10) -> tuple[int, float]:
    model = tiny_vit(patch_size).to(device).eval()
    images = torch.randn(BATCH, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(3):  # warm-up: first calls include kernel compilation
            model["blocks"](model["embed"](patchify(images, patch_size)))
        if device == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            model["blocks"](model["embed"](patchify(images, patch_size)))
        if device == "mps":
            torch.mps.synchronize()
    tokens = (224 // patch_size) ** 2
    return tokens, (time.perf_counter() - start) / repeats * 1000


def flops_per_layer(n: int) -> tuple[float, float]:
    # Linear parts (QKV, output proj, MLP) scale with n. Attention scores scale with n^2.
    linear = 2 * n * (4 * D * D + 8 * D * D)
    attention = 2 * 2 * n * n * D
    return linear, attention


results = {p: time_forward(p) for p in (16, 8)}
for p, (n, ms) in results.items():
    lin, att = flops_per_layer(n)
    print(f"patch {p:2d}: {n:4d} tokens  {ms:7.1f} ms/batch   FLOPs share: linear {lin/(lin+att):.0%}, attention {att/(lin+att):.0%}")
print(f"token ratio: {results[8][0] / results[16][0]:.0f}x   time ratio: {results[8][1] / results[16][1]:.1f}x   (device: {device})")
