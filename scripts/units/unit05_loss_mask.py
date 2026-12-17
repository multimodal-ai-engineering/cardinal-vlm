"""Unit 5 experiment: loss on answer tokens only vs. on all text tokens.

Same model, data, seed and steps. We report each run's own training loss, its loss on
answer tokens only (the fair comparison), and answer accuracy on new scenes.
"""

import os
import random
import time

import numpy as np
import torch
from torch import nn

import scripts.units.unit03_no_rope as u  # build(), tokenizer, config, device
from model.vlm import IMAGE_TOKEN_ID
from track_a.scenes import make_scene

STEPS, BATCH = int(os.environ.get("STEPS", 400)), 64
os.environ.setdefault("VIS_POS", "sincos")
tok = u.tok


def pick_question(scene, rng):
    # Counting and color only: both learnable in a few hundred steps (Unit 3).
    qa = [(q, a) for q, a in scene.qa if q.startswith("How many shapes") or q.startswith("What color")]
    return rng.choice(qa)


def encode(seed, rng):
    scene = make_scene(seed)
    q, a = pick_question(scene, rng)
    prompt = tok.encode(f"Question: {q}\nAnswer:")
    answer = tok.encode(f" {a}") + tok.encode("\n") + [tok.eos_token_id]
    image = torch.from_numpy(np.asarray(scene.image, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)
    return image, [IMAGE_TOKEN_ID] * 64 + prompt, answer, a


def make_set(seeds):
    rng = random.Random(seeds[0])
    rows = [encode(s, rng) for s in seeds]
    width = max(len(p) + len(a) for _, p, a, _ in rows)
    ids = torch.full((len(rows), width), tok.pad_token_id)
    answer_mask = torch.zeros_like(ids)
    text_mask = torch.zeros_like(ids)
    for i, (_, p, a, _) in enumerate(rows):
        ids[i, : len(p) + len(a)] = torch.tensor(p + a)
        answer_mask[i, len(p) : len(p) + len(a)] = 1
        text_mask[i, 64 : len(p) + len(a)] = 1  # every text token, image placeholders excluded
    return torch.stack([r[0] for r in rows]), ids, answer_mask, text_mask, rows


def masked_loss(logits, ids, mask):
    # Position t predicts token t+1, so the mask is read one step ahead.
    targets = ids[:, 1:].masked_fill(ids[:, 1:] == IMAGE_TOKEN_ID, 0)  # masked out below anyway
    per_token = nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
    ).view(ids.shape[0], -1)
    m = mask[:, 1:].float()
    return (per_token * m).sum() / m.sum()


def accuracy(model, test):
    images, _, _, _, rows = test
    correct = 0
    with torch.no_grad():
        for i in range(0, len(rows), 100):
            chunk = rows[i : i + 100]
            width = max(len(p) for _, p, _, _ in chunk)
            # Left-pad prompts so the next-token prediction is always at the last position.
            ids = torch.tensor([[tok.pad_token_id] * (width - len(p)) + p for _, p, _, _ in chunk])
            logits, _ = model(ids.to(u.device), images[i : i + 100].to(u.device), use_sdpa=True)
            preds = logits[:, -1].argmax(-1).tolist()
            correct += sum(tok.vocab[p] == a for p, (_, _, _, a) in zip(preds, chunk))
    return correct / len(rows)


def run(arm, train, test):
    model = u.build("rope")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    images, ids, answer_mask, text_mask, _ = train
    train_mask = answer_mask if arm == "answer_only" else text_mask
    g = torch.Generator().manual_seed(u.SEED)
    start = time.time()
    for _ in range(STEPS):
        idx = torch.randint(0, len(ids), (BATCH,), generator=g)
        b_ids = ids[idx].to(u.device)
        logits, _ = model(b_ids, images[idx].to(u.device), use_sdpa=True)
        loss = masked_loss(logits, b_ids, train_mask[idx].to(u.device))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    t_images, t_ids, t_answer_mask, _, _ = test
    with torch.no_grad():
        logits, _ = model(t_ids.to(u.device), t_images.to(u.device), use_sdpa=True)
        answer_loss = masked_loss(logits, t_ids.to(u.device), t_answer_mask.to(u.device)).item()
    print(f"{arm:12s} own train loss {loss.item():.3f} | test loss on answers only {answer_loss:.3f} | "
          f"answer accuracy {accuracy(model, test):.1%}  ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    train, test = make_set(list(range(20000))), make_set(list(range(2_000_000, 2_001_000)))
    for arm in ["answer_only", "all_tokens"]:
        run(arm, train, test)
