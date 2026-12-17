"""Find media files and read their metadata.

Capture time comes from EXIF DateTimeOriginal when present, else from the file's
mtime; `time_source` records which, because mtime is often the export date. GPS is
read so later stages can derive a city, and it never leaves the local index.

Media types:
- photo
- video
- video_preview: a still frame of a video, exported as a JPEG. Exports name these
  `VIDEO-..._preview.jpeg`. They are read like photos, but they have no camera EXIF
  and a video frame size, so the screenshot metadata rules must not apply to them
  (see filters.exclusion_reason).
"""

import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v", ".avi", ".mkv"}
VIDEO_PREVIEW_PREFIX = "VIDEO-"
VIDEO_PREVIEW_SUFFIX = "_preview.jpeg"

# EXIF tag ids (PIL exposes them as numbers).
EXIF_IFD = 0x8769
GPS_IFD = 0x8825
TAG_MAKE = 271
TAG_MODEL = 272
TAG_DATETIME = 306
TAG_DATETIME_ORIGINAL = 36867
TAG_USER_COMMENT = 37510


@dataclass
class MediaInfo:
    path: Path
    media_type: str  # "photo", "video" or "video_preview"
    file_format: str  # lowercase extension without the dot
    width: int = 0
    height: int = 0
    duration_s: float | None = None
    captured_at: datetime | None = None
    time_source: str = "mtime"  # "exif", "video_tag" or "mtime"
    gps_lat: float | None = None
    gps_lon: float | None = None
    camera_make: str | None = None
    camera_model: str | None = None
    exif_says_screenshot: bool = False
    extra: dict = field(default_factory=dict)


def walk(folder: Path) -> list[Path]:
    """All photo and video files under folder, skipping dotfiles and dot-directories."""
    found = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file() and media_type_of(path):
            found.append(path)
    return found


def media_type_of(path: Path, metadata_says_video: bool = False) -> str | None:
    """Media type from the file name, or None for files we do not index.

    `metadata_says_video` is for inputs that carry library metadata, such as the
    planned osxphotos reader (`PhotoInfo.ismovie`, see photos_library.py). An image
    file that the library calls a video is a still frame of that video.
    """
    suffix = path.suffix.lower()
    if suffix in PHOTO_EXTENSIONS:
        if metadata_says_video or is_video_preview_name(path.name):
            return "video_preview"
        return "photo"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    return None


def is_video_preview_name(name: str) -> bool:
    return name.startswith(VIDEO_PREVIEW_PREFIX) and name.lower().endswith(VIDEO_PREVIEW_SUFFIX)


def read_info(path: Path, metadata_says_video: bool = False) -> MediaInfo:
    kind = media_type_of(path, metadata_says_video)
    info = MediaInfo(path=path, media_type=kind, file_format=path.suffix.lower().lstrip("."))
    if kind in ("photo", "video_preview"):  # both are image files
        _read_photo(info)
    else:
        _read_video(info)
    if info.captured_at is None:
        info.captured_at = datetime.fromtimestamp(path.stat().st_mtime)
        info.time_source = "mtime"
    return info


def _read_photo(info: MediaInfo) -> None:
    from PIL import Image

    with Image.open(info.path) as image:
        info.width, info.height = image.size
        exif = image.getexif()
    sub = exif.get_ifd(EXIF_IFD)
    info.camera_make = _clean(exif.get(TAG_MAKE))
    info.camera_model = _clean(exif.get(TAG_MODEL))
    # iOS writes "Screenshot" into UserComment for screenshots.
    comment = sub.get(TAG_USER_COMMENT)
    if isinstance(comment, bytes):
        comment = comment.decode("utf-8", errors="ignore")
    info.exif_says_screenshot = bool(comment) and "screenshot" in str(comment).lower()
    stamp = sub.get(TAG_DATETIME_ORIGINAL) or exif.get(TAG_DATETIME)
    parsed = _parse_exif_time(stamp)
    if parsed:
        info.captured_at, info.time_source = parsed, "exif"
    info.gps_lat, info.gps_lon = _parse_gps(exif.get_ifd(GPS_IFD))


def _clean(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip("\x00 ").strip()
    return text or None


def _parse_exif_time(value) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(str(value).strip("\x00 ")[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def _parse_gps(gps: dict) -> tuple[float | None, float | None]:
    # GPS tags: 1 lat ref, 2 lat, 3 lon ref, 4 lon. Values are (deg, min, sec) rationals.
    try:
        lat = _dms_to_degrees(gps[2], gps.get(1, "N"))
        lon = _dms_to_degrees(gps[4], gps.get(3, "E"))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None, None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None, None
    return lat, lon


def _dms_to_degrees(dms, ref) -> float:
    degrees, minutes, seconds = (float(x) for x in dms)
    value = degrees + minutes / 60 + seconds / 3600
    return -value if str(ref).upper().startswith(("S", "W")) else value


def _read_video(info: MediaInfo) -> None:
    probe = ffprobe(info.path)
    stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    info.width = int(stream.get("width") or 0)
    info.height = int(stream.get("height") or 0)
    duration = probe.get("format", {}).get("duration") or stream.get("duration")
    info.duration_s = float(duration) if duration else None
    tags = probe.get("format", {}).get("tags", {})
    created = tags.get("creation_time") or tags.get("com.apple.quicktime.creationdate")
    if created:
        try:
            # Keep wall-clock time without tz so photos and videos sort together.
            info.captured_at = datetime.fromisoformat(created)
            info.captured_at = info.captured_at.replace(tzinfo=None)
            info.time_source = "video_tag"
        except ValueError:
            pass


def ffprobe(path: Path) -> dict:
    # ffprobe is a local binary; it opens no network connection for a local file path.
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
         str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def video_middle_frame(path: Path, duration_s: float | None):
    """One RGB frame from the middle of a video, for embedding and quality."""
    from io import BytesIO

    from PIL import Image

    middle = (duration_s or 0) / 2
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{middle:.2f}", "-i", str(path), "-frames:v", "1",
         "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True, check=True,
    )
    return Image.open(BytesIO(result.stdout)).convert("RGB")
