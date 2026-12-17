"""Decide which items are previews and which are excluded by default.

Exclusion is a default, not a deletion: `cardinal excluded` lists excluded items and
`cardinal include` brings one back. Two signals feed the screenshot/document check:
metadata (format, camera EXIF, screen-like size) and SigLIP zero-shot labels.
Videos and video stills follow stricter rules; see video_exclusion_reason.
"""

import re

# Long side below this is treated as a derivative or thumbnail, not an original.
PREVIEW_MAX_LONG_SIDE = 1600
PREVIEW_NAME = re.compile(r"_preview$", re.IGNORECASE)

# A non-photo label must win with at least this probability to exclude on its own.
ZERO_SHOT_THRESHOLD = 0.6
# With screen-like metadata, a weaker zero-shot screenshot score is enough.
ZERO_SHOT_WITH_METADATA = 0.35

# Screen recordings are named like "ScreenRecording_..." (iOS) or "Screen Recording ..."
# (macOS). Only metadata marks a video as a screen recording.
SCREEN_RECORDING_NAME = re.compile(r"screen[ _-]?recording", re.IGNORECASE)
VIDEO_TYPES = ("video", "video_preview")

# Common phone and laptop screen aspect ratios (long side / short side).
SCREEN_ASPECTS = (2.164, 2.17, 2.22, 2.0, 1.778, 1.6, 1.333)


def is_preview(stem: str, media_type: str, width: int, height: int) -> bool:
    if PREVIEW_NAME.search(stem):
        return True
    # Small videos are common originals, so the size rule applies to photos only.
    return media_type == "photo" and 0 < max(width, height) < PREVIEW_MAX_LONG_SIDE


def screen_like_metadata(has_camera: bool, width: int, height: int) -> bool:
    """No camera EXIF and a screen aspect ratio: typical of screenshots and screen saves."""
    if has_camera or not width or not height:
        return False
    aspect = max(width, height) / min(width, height)
    return any(abs(aspect - target) < 0.01 for target in SCREEN_ASPECTS)


def exclusion_reason(
    exif_says_screenshot: bool,
    file_format: str,
    has_camera: bool,
    screen_like: bool,
    label_probs: dict[str, float],
    media_type: str = "photo",
    name: str = "",
    library_says_screen_recording: bool = False,
) -> str | None:
    """Return why an item is excluded by default, or None to keep it."""
    if media_type in VIDEO_TYPES:
        return video_exclusion_reason(label_probs, name, library_says_screen_recording)
    # Metadata alone is enough when it is unambiguous.
    if exif_says_screenshot or (screen_like and file_format == "png"):
        return "screenshot"
    top_label = max(label_probs, key=label_probs.get)
    # A file with camera EXIF came from a camera, so it cannot be a screenshot. On the dev
    # set, SigLIP called many such photos "screenshot" (text-heavy scenes, screens).
    if top_label == "screenshot" and has_camera:
        return None
    if top_label != "photo" and label_probs[top_label] >= ZERO_SHOT_THRESHOLD:
        return top_label
    if screen_like and label_probs.get("screenshot", 0.0) >= ZERO_SHOT_WITH_METADATA:
        return "screenshot"
    return None


def video_exclusion_reason(label_probs: dict[str, float], name: str,
                           library_says_screen_recording: bool) -> str | None:
    """Videos and video stills: screen recordings by metadata, content labels strictly.

    A still frame of a video has no camera EXIF and a 16:9 size, so the photo metadata
    rules would call it a screenshot. Dark party footage also scores high on SigLIP's
    "screenshot" label. Neither says anything about a screen, so neither is used.
    """
    from cardinal import config

    if library_says_screen_recording or SCREEN_RECORDING_NAME.search(name):
        return "screen_recording"
    threshold = config.load()["filters"]["video_content_threshold"]
    content = {k: v for k, v in label_probs.items() if k in ("receipt", "document", "id_card")}
    if content:
        top = max(content, key=content.get)
        if content[top] >= threshold:
            return top
    return None
