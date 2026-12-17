"""Unit 3 experiment: can Track A tell left from right without RoPE?

Focused task so each arm trains in under 2 minutes: two objects per scene, one
position question each ("Is the A left of the B?" / "above"), answer yes or no.
Three arms, same seed and data:
  rope          - the normal model
  no_rope       - RoPE removed from the decoder
  no_rope_no_vis_pos - also zero and freeze the vision encoder's position table
"""

import os
import random
import sys
import time

import numpy as np
import torch
import yaml

from model.lm import LMConfig
from model.vision import VisionConfig
from model.vlm import IMAGE_TOKEN_ID, VLM
from track_a.scenes import position_questions, render, sample_layout
from track_a.tokenizer import SceneTokenizer
from train.train import init_weights

STEPS = int(os.environ.get("STEPS") or (sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].isdigit() else 600))
BATCH, LR = 64, float(os.environ.get("LR", 2e-3))
SEED = int(os.environ.get("SEED", 0))
device = os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
cfg = yaml.safe_load(open("configs/track_a.yaml"))["model"]
# Shallower than full Track A (2 + 2 layers instead of 4 + 4) so three arms fit in
# 5 minutes. The question is where position comes from, not how much capacity helps.
cfg["vision"]["num_layers"] = 2
cfg["lm"]["num_layers"] = 2
tok = SceneTokenizer()


def make_example(rng: random.Random):
    while True:
        objects, _, _ = sample_layout(rng)
        if len(objects) >= 2:
            break
    objects = rng.sample(objects, 2)  # keep two objects; render only those
    q, a = rng.choice(position_questions(objects))
    image = np.asarray(render(objects, None, None), dtype=np.float32) / 127.5 - 1  # SigLIP norm
    return torch.from_numpy(image).permute(2, 0, 1), q, a


def make_set(n: int, seed: int):
    rng = random.Random(seed)
    images, ids, answers = [], [], []
    n_img = (cfg["vision"]["image_size"] // cfg["vision"]["patch_size"]) ** 2
    for _ in range(n):
        img, q, a = make_example(rng)
        text = tok.encode(f"{q}\nAnswer: {a}")
        images.append(img)
        ids.append([IMAGE_TOKEN_ID] * n_img + text)
        answers.append(a)
    # "left of" is one word longer than "above": left-pad so the answer is always last.
    width = max(len(x) for x in ids)
    ids = [[tok.pad_token_id] * (width - len(x)) + x for x in ids]
    return torch.stack(images), torch.tensor(ids), answers


def build(arm: str) -> VLM:
    torch.manual_seed(SEED)
    lm = LMConfig(vocab_size=tok.vocab_size, use_rope=(arm == "rope"), **cfg["lm"])
    model = VLM(VisionConfig(**cfg["vision"]), lm, True, True, True, cfg["pixel_shuffle"])
    init_weights(model)
    if os.environ.get("VIS_POS") == "sincos":
        from scripts.units.sincos import sincos_2d
        grid = cfg["vision"]["image_size"] // cfg["vision"]["patch_size"]
        model.vision.embed.position.data.copy_(sincos_2d(grid, cfg["vision"]["hidden_size"]))
    if arm == "no_rope_no_vis_pos":
        model.vision.embed.position.data.zero_()
        model.vision.embed.position.requires_grad_(False)
    return model.to(device)


def run(arm, train, test):
    model = build(arm)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    images, ids, _ = train
    loss_mask = torch.zeros_like(ids)
    loss_mask[:, -1] = 1  # loss only on the answer token
    start = time.time()
    g = torch.Generator().manual_seed(SEED)
    for step in range(STEPS):
        idx = torch.randint(0, len(ids), (BATCH,), generator=g)
        _, loss = model(ids[idx].to(device), images[idx].to(device), loss_mask[idx].to(device), use_sdpa=True)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    t_images, t_ids, t_answers = test
    with torch.no_grad():
        logits, _ = model(t_ids[:, :-1].to(device), t_images.to(device), use_sdpa=True)
    preds = [tok.vocab[i] for i in logits[:, -1].argmax(-1).tolist()]
    acc = np.mean([p == a for p, a in zip(preds, t_answers)])
    yes_rate = np.mean([p == "yes" for p in preds])
    print(f"{arm:20s} loss {loss.item():.3f}  test acc {acc:.1%}  says 'yes' {yes_rate:.0%}  ({time.time() - start:.0f} s)")


if __name__ == "__main__":
  train, test = make_set(20000, seed=1), make_set(1000, seed=2_000_000)
  print(f"device {device}, {STEPS} steps x {BATCH}; test 'yes' share {np.mean([a == 'yes' for a in test[2]]):.0%}")
  ARMS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["rope", "no_rope", "no_rope_no_vis_pos"]
  for arm in ARMS:
      run(arm, train, test)
