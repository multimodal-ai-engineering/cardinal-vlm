"""Unit 7 experiment: double the data vs. double the steps (small 2+2-layer Track A model).

All question types, answer-only loss, seed 0, same eval set of new scenes.
"""

import random
import time

import torch

import scripts.units.unit03_no_rope as u
import scripts.units.unit05_loss_mask as h

# Checked in order, longest prefix first: "Is there a letter" also starts with "Is the".
# (The first run of this script had them the other way round, so its per-type
# "position" numbers mixed in letter-present questions; overall accuracy was unaffected.)
TYPES = {"How many shapes": "count all", "How many": "count one shape", "What color": "color",
         "What shape": "shape", "Is there a letter": "letter present", "Is the": "position",
         "What letter": "which letter"}


def qtype(q):
    return next(v for k, v in TYPES.items() if q.startswith(k))


h.pick_question = lambda scene, rng: rng.choice(scene.qa)  # every question type, not just count/color


def per_type_accuracy(model, test):
    images, _, _, _, rows = test
    hits, totals = {}, {}
    with torch.no_grad():
        for i in range(0, len(rows), 100):
            chunk = rows[i : i + 100]
            width = max(len(p) for _, p, _, _ in chunk)
            ids = torch.tensor([[u.tok.pad_token_id] * (width - len(p)) + p for _, p, _, _ in chunk])
            logits, _ = model(ids.to(u.device), images[i : i + 100].to(u.device), use_sdpa=True)
            for pred, (_, p, _, a) in zip(logits[:, -1].argmax(-1).tolist(), chunk):
                question = u.tok.decode(p[64:]).split("Question:")[-1].split("\n")[0].strip()
                t = qtype(question)
                totals[t] = totals.get(t, 0) + 1
                hits[t] = hits.get(t, 0) + (u.tok.vocab[pred] == a)
    overall = sum(hits.values()) / sum(totals.values())
    return overall, {t: hits[t] / totals[t] for t in totals}


def run(name, n_scenes, steps, test):
    train = h.make_set(list(range(n_scenes)))
    model = u.build("rope")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    images, ids, answer_mask, _, _ = train
    g = torch.Generator().manual_seed(u.SEED)
    start = time.time()
    for _ in range(steps):
        idx = torch.randint(0, len(ids), (h.BATCH,), generator=g)
        b = ids[idx].to(u.device)
        logits, _ = model(b, images[idx].to(u.device), use_sdpa=True)
        loss = h.masked_loss(logits, b, answer_mask[idx].to(u.device))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    overall, by_type = per_type_accuracy(model, test)
    epochs = steps * h.BATCH / n_scenes
    print(f"{name:18s} {n_scenes:6d} scenes {steps:4d} steps ({epochs:.1f} passes) -> overall {overall:.1%}  "
          f"({time.time() - start:.0f} s)")
    print("    " + "  ".join(f"{t} {a:.0%}" for t, a in sorted(by_type.items())))


if __name__ == "__main__":
    random.seed(0)
    test = h.make_set(list(range(2_000_000, 2_002_000)))
    for name, n, s in [("baseline", 10000, 300), ("double the data", 20000, 300), ("double the steps", 10000, 600)]:
        run(name, n, s, test)
