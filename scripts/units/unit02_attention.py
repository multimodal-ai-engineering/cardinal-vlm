"""Unit 2: train a one-layer attention model on a copy task and plot its attention weights.

Usage: python scripts/units/unit02_attention.py [--no-mask]
"""

import sys

import matplotlib.pyplot as plt
import torch
from torch import nn

from model.attention import attention, causal_mask

VOCAB, HALF, D, STEPS = 8, 8, 32, 400
SEQ = 2 * HALF
USE_MASK = "--no-mask" not in sys.argv
torch.manual_seed(0)


def batch(n: int) -> torch.Tensor:
    first = torch.randint(0, VOCAB, (n, HALF))
    return torch.cat([first, first], dim=1)  # second half repeats the first


class OneLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, D)
        self.pos = nn.Embedding(SEQ, D)  # needed to learn "look back 7 positions"
        self.q, self.k, self.v = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
        self.out = nn.Linear(D, VOCAB)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        mask = causal_mask(ids.shape[1]) if USE_MASK else None
        h, w = attention(self.q(x), self.k(x), self.v(x), mask)
        return self.out(h), w


def second_half_loss(model, ids):
    # Predict token t+1 from positions <= t. Only the second half is predictable.
    logits, _ = model(ids[:, :-1])
    targets = ids[:, 1:]
    lo = HALF - 1  # first prediction whose target is a repeat
    return nn.functional.cross_entropy(logits[:, lo:].reshape(-1, VOCAB), targets[:, lo:].reshape(-1))


def all_positions_loss(model, ids):
    # The standard language-model objective: predict every next token.
    logits, _ = model(ids[:, :-1])
    return nn.functional.cross_entropy(logits.reshape(-1, VOCAB), ids[:, 1:].reshape(-1))


model = OneLayer()
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(STEPS + 1):
    loss = all_positions_loss(model, batch(64))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}  train loss {loss.item():.3f}")
print(f"chance level: ln({VOCAB}) = {torch.log(torch.tensor(VOCAB.__float__())):.3f}")

with torch.no_grad():
    ids = batch(1)
    _, w = model(ids[:, :-1])
label = "masked" if USE_MASK else "nomask"
plt.figure(figsize=(4.5, 4))
plt.imshow(w[0], cmap="viridis")
plt.xlabel("key position j (looked at)"); plt.ylabel("query position i (looking)")
plt.title(f"attention weights ({label})")
plt.colorbar(); plt.tight_layout()
plt.savefig(f"runs/units/unit02_heatmap_{label}.png", dpi=120)
print("row 10 weights:", [round(x, 2) for x in w[0, 10].tolist()])


# --- Unit 2 experiment checks -------------------------------------------------
def first_half_loss(model, ids):
    # Targets 1..HALF-1 are random tokens: no honest model can beat ln(VOCAB) here.
    logits, _ = model(ids[:, :-1])
    return nn.functional.cross_entropy(
        logits[:, : HALF - 1].reshape(-1, VOCAB), ids[:, 1:HALF].reshape(-1)
    )


def generate_accuracy(model, ids):
    # Real use: write the second half one token at a time from the prefix only.
    seq = ids[:, :HALF]
    for _ in range(HALF):
        logits, _ = model(seq)
        seq = torch.cat([seq, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return (seq[:, HALF:] == ids[:, HALF:]).float().mean().item()


with torch.no_grad():
    test = batch(512)
    print(f"[{label}] second-half train loss {second_half_loss(model, test).item():.3f} | "
          f"first-half loss {first_half_loss(model, test).item():.3f} | "
          f"generation accuracy {generate_accuracy(model, test):.1%} (chance {1/VOCAB:.1%})")
