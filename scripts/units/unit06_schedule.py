"""Unit 6: plot the real learning-rate schedule from train/train.py (Track A config)."""

import matplotlib.pyplot as plt
import yaml

from train.train import lr_at

tcfg = yaml.safe_load(open("configs/track_a.yaml"))["train"]
steps = range(tcfg["steps"])
lrs = [lr_at(s, tcfg) for s in steps]
for s in [0, 49, 99, 100, 750, 1499]:
    print(f"step {s:4d}: lr {lrs[s]:.2e}")
plt.figure(figsize=(6, 3))
plt.plot(steps, lrs)
plt.axvline(tcfg["warmup_steps"], ls="--", c="gray")
plt.text(tcfg["warmup_steps"] + 15, max(lrs) * 0.5, "end of warmup")
plt.xlabel("step"); plt.ylabel("learning rate"); plt.title("Track A schedule: warmup 100, cosine to 1e-4")
plt.tight_layout(); plt.savefig("runs/units/unit06_lr_schedule.png", dpi=120)
