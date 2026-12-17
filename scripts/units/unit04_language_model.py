"""Unit 4: train the Track A decoder alone as a text language model on scene captions.

Usage: python -m scripts.units.unit04_language_model [lr]
Prints the next-token shift, trains with a train/val split, overfits one batch,
and saves the loss curves.
"""

import math
import os
import sys

import matplotlib.pyplot as plt
import torch
import yaml
from torch import nn

from model.lm import LanguageModel, LMConfig
from track_a.scenes import make_scene
from track_a.tokenizer import SceneTokenizer

LR = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3
STEPS, BATCH, SEED = 300, 32, 0
device = os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
tok = SceneTokenizer()
torch.manual_seed(SEED)


def encode_captions(seeds):
    rows = [tok.encode(make_scene(s).caption) + [tok.eos_token_id] for s in seeds]
    width = max(map(len, rows))
    ids = torch.full((len(rows), width), tok.pad_token_id)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
    return ids


def lm_loss(model, ids):
    inputs, targets = ids[:, :-1], ids[:, 1:]  # the next-token shift
    logits = model(input_ids=inputs, use_sdpa=True)
    # Padding is not a token to predict: ignore it in the loss.
    return nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=tok.pad_token_id
    )


def new_model():
    torch.manual_seed(SEED)
    cfg = yaml.safe_load(open("configs/track_a.yaml"))["model"]["lm"]
    model = LanguageModel(LMConfig(vocab_size=tok.vocab_size, **cfg)).to(device)
    for p in model.parameters():  # same small init as train/train.py
        if p.dim() > 1:
            nn.init.normal_(p, std=0.02)
    return model


def train(model, data, steps, batch_fn):
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    history = []
    for step in range(steps):
        loss = lm_loss(model, batch_fn(step).to(device))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append(loss.item())
    return history


train_ids, val_ids = encode_captions(range(5000)), encode_captions(range(1_000_000, 1_000_500))

# 1. The shift, on one caption.
row = train_ids[3][train_ids[3] != tok.pad_token_id].tolist()
print("input :", [tok.vocab[i] for i in row[:-1]][:9], "...")
print("target:", [tok.vocab[i] for i in row[1:]][:9], "...")
print(f"vocab {tok.vocab_size}: loss at random guessing = ln({tok.vocab_size}) = {math.log(tok.vocab_size):.2f}")

# 2. Normal training with a held-out validation set.
g = torch.Generator().manual_seed(SEED)
model = new_model()
hist = train(model, train_ids, STEPS, lambda s: train_ids[torch.randint(0, len(train_ids), (BATCH,), generator=g)])
with torch.no_grad():
    val = lm_loss(model, val_ids.to(device)).item()
print(f"lr {LR:g}: train loss step 0 {hist[0]:.2f} -> step {STEPS} {sum(hist[-20:]) / 20:.3f} | val loss {val:.3f}")

# 3. Overfit one batch of 8 captions: a working loop must drive this near zero.
one = train_ids[:8]
over = train(new_model(), one, 200, lambda s: one)
print(f"overfit one batch: {over[0]:.2f} -> {over[-1]:.4f}")

plt.figure(figsize=(6, 3.5))
plt.plot(hist, label="train (fresh batches)")
plt.plot(over, label="one batch, repeated")
plt.axhline(val, ls="--", c="gray", label=f"val after {STEPS} steps")
plt.yscale("log"); plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.title(f"lr {LR:g}")
plt.tight_layout(); plt.savefig(f"runs/units/unit04_loss_lr{LR:g}.png", dpi=120)
