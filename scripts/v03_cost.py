"""v0.3 step-time estimate: FLOP counts plus a CPU timing of the two encoders.

    uv run python scripts/v03_cost.py            # FLOPs and the CPU ratio, ~1 min
    uv run python scripts/v03_cost.py --no-bench # FLOPs only

The v0.2 runs measured A100 seconds per step (COSTS.md, configs/track_b_*.yaml).
A v0.3 step does different work: 512 px views (1024 patches instead of 196),
64 tokens per view, and 2048-token rows for the document stages. This script
counts forward FLOPs of each part, so a measured v0.2 step time can be scaled
by the FLOP ratio. It assumes the A100 runs both at the same utilization; the
smoke run (30 steps) of each stage checks that before the full run.

The CPU timing checks one assumption the FLOP count hides: that attention over
1024 patches costs what the FLOPs say (the encoder runs SDPA). Random weights,
fp32, batch 2, fastest of 5 calls; only the ratio between 512 and 224 is used.
"""

import argparse
import time

import torch

from model.lm import SMOLLM2_360M
from model.vision import VisionConfig, VisionEncoder


def encoder_flops(cfg: VisionConfig) -> float:
    """Forward FLOPs of one view: 2 x params x tokens for the dense layers,
    plus 4 x T^2 x d per layer for the attention scores and weighted sum."""
    t, d, layers = cfg.num_patches, cfg.hidden_size, cfg.num_layers
    dense_params = layers * (4 * d * d + 2 * d * cfg.mlp_size)
    return 2 * dense_params * t + layers * 4 * t * t * d


def lm_flops_per_token(seq_len: int) -> float:
    """Forward FLOPs per LM token: 2 x non-embedding params, plus attention over the
    full row (the packed block-diagonal mask does not skip work)."""
    c = SMOLLM2_360M
    kv = c.hidden_size * c.num_kv_heads // c.num_heads
    per_layer = (
        2 * c.hidden_size * c.hidden_size + 2 * c.hidden_size * kv + 3 * c.hidden_size * c.mlp_size
    )
    dense = 2 * c.num_layers * per_layer + 2 * c.hidden_size * c.vocab_size  # + the tied head
    return dense + 4 * seq_len * c.hidden_size * c.num_layers


def time_encoder(image_size: int, batch: int = 2, repeats: int = 5) -> float:
    """Seconds per view, the fastest of `repeats` calls: a laptop running other
    work makes the mean noisy, the minimum much less so."""
    torch.manual_seed(0)
    model = VisionEncoder(VisionConfig(image_size=image_size)).eval()
    x = torch.randn(batch, 3, image_size, image_size)
    times = []
    with torch.inference_mode():
        model(x, use_sdpa=True)  # warm-up
        for _ in range(repeats):
            start = time.perf_counter()
            model(x, use_sdpa=True)
            times.append(time.perf_counter() - start)
    return min(times) / batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-bench", action="store_true")
    args = parser.parse_args()
    f224, f512 = (
        encoder_flops(VisionConfig(image_size=224)),
        encoder_flops(VisionConfig(image_size=512)),
    )
    print(f"encoder forward per view: 224 {f224 / 1e9:.1f} GFLOP, 512 {f512 / 1e9:.1f} GFLOP, "
          f"ratio {f512 / f224:.2f}")  # fmt: skip
    for t in (512, 1024, 2048):
        print(f"LM forward per token at seq {t}: {lm_flops_per_token(t) / 1e9:.3f} GFLOP")
    if not args.no_bench:
        s224, s512 = time_encoder(224), time_encoder(512)
        print(f"CPU encoder forward per view: 224 {s224 * 1e3:.0f} ms, 512 {s512 * 1e3:.0f} ms, "
              f"ratio {s512 / s224:.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
