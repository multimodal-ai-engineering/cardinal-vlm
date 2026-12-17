"""A simple per-item quality score from sharpness and exposure.

Both are measured on a small grayscale copy so the cost does not grow with resolution,
and so a preview and its full-size original score about the same.
"""

import numpy as np

ANALYSIS_SIDE = 512
# Laplacian variance at which we call an image fully sharp (on the 512 px copy).
SHARP_VARIANCE = 300.0


def grayscale_small(image) -> np.ndarray:
    small = image.convert("L")
    small.thumbnail((ANALYSIS_SIDE, ANALYSIS_SIDE))
    return np.asarray(small, dtype=np.float32)


def laplacian_variance(gray: np.ndarray) -> float:
    # 4-neighbour Laplacian; low variance means few edges, which usually means blur.
    lap = (
        -4 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1] + gray[2:, 1:-1]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
    )
    return float(lap.var())


def exposure_score(gray: np.ndarray) -> float:
    """1.0 for mid-tone mean with few clipped pixels, toward 0 for dark or blown out."""
    mean = gray.mean() / 255.0
    clipped = float(((gray < 5) | (gray > 250)).mean())
    centered = 1.0 - abs(mean - 0.5) * 2
    return max(0.0, centered * (1.0 - clipped))


def quality(image) -> dict:
    gray = grayscale_small(image)
    sharpness = laplacian_variance(gray)
    exposure = exposure_score(gray)
    sharp_norm = min(1.0, sharpness / SHARP_VARIANCE)
    return {
        "sharpness": sharpness,
        "exposure": exposure,
        "quality": 0.6 * sharp_norm + 0.4 * exposure,
    }
