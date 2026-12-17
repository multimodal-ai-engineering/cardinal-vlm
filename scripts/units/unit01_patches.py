"""Unit 1: patchify one image and draw the patch grid."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from model.vision import patchify


def toy_scene() -> Image.Image:
    # A Track A-style scene: red square top-left, blue circle bottom-right.
    img = Image.new("RGB", (64, 64), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([4, 4, 26, 26], fill="red")
    d.ellipse([38, 38, 60, 60], fill="blue")
    return img


img = toy_scene()
x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().unsqueeze(0) / 255  # (1, 3, 64, 64)
patches = patchify(x, patch_size=16)
print("image  :", tuple(x.shape))
print("patches:", tuple(patches.shape), "-> 16 tokens, each 3*16*16 = 768 numbers")

# Which patches contain color? Mean "non-whiteness" per patch, laid out on the 4x4 grid.
ink = (1 - patches).mean(-1).reshape(4, 4)
print("ink per patch (4x4 grid, row-major token order):")
print(np.round(ink.numpy(), 2))

fig, axes = plt.subplots(4, 4, figsize=(4, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(patches[0, i].reshape(3, 16, 16).permute(1, 2, 0).numpy())
    ax.set_title(f"t{i}", fontsize=7)
    ax.axis("off")
plt.tight_layout()
plt.savefig("runs/units/unit01_patch_grid.png", dpi=120)
print("saved runs/units/unit01_patch_grid.png")
