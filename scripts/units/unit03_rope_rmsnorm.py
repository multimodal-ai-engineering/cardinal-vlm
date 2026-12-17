"""Unit 3: RoPE rotates vectors by position; RMSNorm rescales them. Uses the real functions in model/lm.py."""

import matplotlib.pyplot as plt
import torch

from model.lm import RMSNorm, apply_rope, rope_cos_sin

torch.manual_seed(0)
HEAD_DIM, THETA = 8, 10000.0


def rope_at(x: torch.Tensor, position: int) -> torch.Tensor:
    cos, sin = rope_cos_sin(torch.tensor([[position]]), HEAD_DIM, THETA)
    return apply_rope(x.view(1, 1, 1, HEAD_DIM), cos.unsqueeze(1), sin.unsqueeze(1)).view(HEAD_DIM)


# 1. One vector at positions 0..7. Pair 0 = dims (0, 4) in the half-split convention.
q = torch.randn(HEAD_DIM)
pts = torch.stack([rope_at(q, p) for p in range(8)])
print("pair 0 (dims 0 and 4) at positions 0..7:")
for p, v in enumerate(pts):
    print(f"  pos {p}: ({v[0]:+.2f}, {v[4]:+.2f})  length {v[[0, 4]].norm():.2f}")

# 2. The key property: the score depends only on the distance between positions.
k = torch.randn(HEAD_DIM)
print("\nq·k after RoPE, same 2-token gap at different places:")
for m, n in [(2, 0), (7, 5), (102, 100)]:
    print(f"  q at {m:3d}, k at {n:3d}: {rope_at(q, m) @ rope_at(k, n):+.4f}")
print(f"  q at   0, k at   2: {rope_at(q, 0) @ rope_at(k, 2):+.4f}   (gap -2: different)")

# 3. RMSNorm: divide by the root-mean-square, then a learned per-dim gain (starts at 1).
x = torch.tensor([[50.0, -30.0, 10.0, 70.0]])
norm = RMSNorm(4, eps=1e-5)
y = norm(x)
print(f"\nRMSNorm in : {x.tolist()[0]}  rms {x.pow(2).mean().sqrt():.1f}")
print(f"RMSNorm out: {[round(v, 3) for v in y.tolist()[0]]}  rms {y.pow(2).mean().sqrt():.3f}  mean {y.mean():.3f}")

fig, ax = plt.subplots(figsize=(4, 4))
ax.plot(pts[:, 0], pts[:, 4], "o-")
for p, v in enumerate(pts):
    ax.annotate(str(p), (v[0], v[4]), textcoords="offset points", xytext=(5, 5))
ax.set_aspect("equal"); ax.axhline(0, lw=0.5); ax.axvline(0, lw=0.5)
ax.set_title("RoPE: pair 0 of one vector, positions 0-7")
plt.tight_layout(); plt.savefig("runs/units/unit03_rope.png", dpi=120)
