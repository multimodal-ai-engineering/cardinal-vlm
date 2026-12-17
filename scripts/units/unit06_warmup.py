"""Unit 6 experiment: warmup vs. no warmup at two peak learning rates.

Reuses the Unit 5 harness (2+2-layer Track A model, counting and color, answer-only loss)
and the real schedule function from train/train.py.
"""

import time

import matplotlib.pyplot as plt
import torch

import scripts.units.unit03_no_rope as u
import scripts.units.unit05_loss_mask as h
from train.train import lr_at

STEPS = 300


def run(peak, warmup, train, test):
    tcfg = {"lr": peak, "min_lr": peak / 10, "warmup_steps": warmup, "steps": STEPS}
    model = u.build("rope")
    opt = torch.optim.AdamW(model.parameters(), lr=peak)
    images, ids, answer_mask, _, _ = train
    g = torch.Generator().manual_seed(u.SEED)
    losses, start = [], time.time()
    for step in range(STEPS):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, tcfg)
        idx = torch.randint(0, len(ids), (h.BATCH,), generator=g)
        b_ids = ids[idx].to(u.device)
        logits, _ = model(b_ids, images[idx].to(u.device), use_sdpa=True)
        loss = h.masked_loss(logits, b_ids, answer_mask[idx].to(u.device))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    model.eval()
    acc = h.accuracy(model, test)
    label = f"lr {peak:g}, warmup {warmup}"
    print(f"{label:22s} max loss steps 0-30 {max(losses[:30]):6.2f} | final loss {sum(losses[-20:]) / 20:.3f} | "
          f"accuracy {acc:.1%}  ({time.time() - start:.0f} s)")
    return label, losses


if __name__ == "__main__":
    train, test = h.make_set(list(range(20000))), h.make_set(list(range(2_000_000, 2_001_000)))
    curves = [run(p, w, train, test) for p in (1e-3, 3e-3) for w in (30, 0)]
    plt.figure(figsize=(6.5, 3.5))
    for label, losses in curves:
        plt.plot(losses, label=label, lw=1)
    plt.yscale("log"); plt.xlabel("step"); plt.ylabel("answer loss"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig("runs/units/unit06_warmup.png", dpi=120)
