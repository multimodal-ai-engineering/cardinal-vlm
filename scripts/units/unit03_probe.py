"""Diagnostic for Unit 3: does the Track A harness learn a color fact and an absolute-position fact?"""

import random
import sys

import numpy as np
import torch

import scripts.units.unit03_no_rope as u  # reuses build(), tokenizer, config, device
from track_a.scenes import SceneObject, render

KIND = sys.argv[1]  # "color" or "left"


def example(rng):
    obj = SceneObject(shape=rng.choice(["circle", "square", "triangle"]),
                      color=rng.choice(["red", "green", "blue"]),
                      row=rng.randrange(3), col=rng.randrange(3))
    if KIND == "color":
        q, a = "Is the object red?", "yes" if obj.color == "red" else "no"
    else:
        q, a = "Is the object at the left?", "yes" if obj.col == 0 else "no"
    img = np.asarray(render([obj], None, None), dtype=np.float32) / 127.5 - 1
    return torch.from_numpy(img).permute(2, 0, 1), q, a


def make_set(n, seed):
    rng = random.Random(seed)
    ims, ids, ans = [], [], []
    for _ in range(n):
        im, q, a = example(rng)
        ims.append(im); ids.append([u.IMAGE_TOKEN_ID] * 64 + u.tok.encode(f"{q}\nAnswer: {a}")); ans.append(a)
    return torch.stack(ims), torch.tensor(ids), ans


u.make_set = make_set
train, test = make_set(5000, 1), make_set(600, 2_000_000)
for arm in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["rope"]):
    u.run(arm, train, test)
