"""Color looks as 3D LUTs that Cardinal computes itself. No third-party LUT files.

A look is a few numbers applied to every color, in this order:
1. lift: raise the blacks (a faded, filmic floor).
2. curve: blend toward a smoothstep S-curve (more contrast in the mid-tones).
3. saturation: scale each color's distance from its gray value.
4. split toning: add one tint to the shadows and another to the highlights.

The look is sampled on a 33 x 33 x 33 grid. The same grid is used two ways:
- photos: Pillow's Color3DLUT filter, once per shot, before the pan and zoom;
- video clips: written as a .cube file for ffmpeg's lut3d filter.
So a photo and a video clip in the same film get the same color.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

LUT_SIZE = 33
# Rec. 709 luma weights.
LUMA = np.array([0.2126, 0.7152, 0.0722])


@dataclass(frozen=True)
class Look:
    name: str
    lift: float = 0.0
    curve: float = 0.0
    saturation: float = 1.0
    shadow_tint: tuple = (0.0, 0.0, 0.0)
    highlight_tint: tuple = (0.0, 0.0, 0.0)


LOOKS = {
    # Gentle contrast, slightly muted, cool shadows and warm highlights.
    "documentary": Look("documentary", lift=0.02, curve=0.35, saturation=0.9,
                        shadow_tint=(-0.01, 0.0, 0.025), highlight_tint=(0.025, 0.01, -0.015)),
    # Punchier contrast and color for fast cuts.
    "montage": Look("montage", curve=0.55, saturation=1.15),
    # Faded blacks, warm cast, low saturation, like old print film.
    "retro": Look("retro", lift=0.08, curve=0.2, saturation=0.7,
                  shadow_tint=(0.02, 0.01, -0.02), highlight_tint=(0.05, 0.03, -0.04)),
    # Flat and even: a little less color, no tint.
    "deadpan": Look("deadpan", curve=0.1, saturation=0.9),
    # Warm and soft: a little lift, golden highlights, full color.
    "nature": Look("nature", lift=0.03, curve=0.25, saturation=1.05,
                   shadow_tint=(0.015, 0.005, -0.01), highlight_tint=(0.045, 0.025, -0.03)),
    # Hard contrast and strong color, slightly cool shadows.
    "sports": Look("sports", curve=0.6, saturation=1.2, shadow_tint=(-0.01, 0.0, 0.02)),
    # Bright and clean, like a sunny postcard: mild contrast, a light warm cast.
    "travel": Look("travel", lift=0.02, curve=0.3, saturation=1.08,
                   highlight_tint=(0.02, 0.015, -0.01)),
}


def apply_look(rgb: np.ndarray, look: Look) -> np.ndarray:
    """Apply a look to colors in [0, 1], shape (..., 3)."""
    x = look.lift + (1.0 - look.lift) * rgb
    smooth = x * x * (3.0 - 2.0 * x)
    x = x + look.curve * (smooth - x)
    gray = (x @ LUMA)[..., None]
    x = gray + look.saturation * (x - gray)
    x = x + np.asarray(look.shadow_tint) * (1.0 - gray) ** 2
    x = x + np.asarray(look.highlight_tint) * gray ** 2
    return np.clip(x, 0.0, 1.0)


def lut_table(look: Look, size: int = LUT_SIZE) -> np.ndarray:
    """(size**3, 3) output colors, red index changing fastest, then green, then blue.

    That order is both the .cube order and the order Pillow's Color3DLUT expects.
    """
    steps = np.linspace(0.0, 1.0, size)
    b, g, r = np.meshgrid(steps, steps, steps, indexing="ij")
    grid = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    return apply_look(grid, look)


def write_cube(look: Look, path: Path, size: int = LUT_SIZE) -> Path:
    lines = [f'TITLE "cardinal {look.name}"', f"LUT_3D_SIZE {size}"]
    lines += [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in lut_table(look, size)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def pillow_filter(look: Look, size: int = LUT_SIZE):
    from PIL import ImageFilter

    return ImageFilter.Color3DLUT(size, lut_table(look, size).ravel().tolist())
