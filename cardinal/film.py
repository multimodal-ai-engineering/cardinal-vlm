"""Draw every frame of a film and encode it with ffmpeg. Read top to bottom.

1. Cards: title, chapter, statistics and end cards are drawn once with Pillow and
   faded in and out. A plain-text style (deadpan, nature, sports, travel) draws each
   card as one centered line.
2. Photos: each photo is opened once at reduced size, fitted to a canvas `zoom`
   times the frame size, and graded with the style's LUT (looks.py). A portrait
   photo sits on a blurred, darkened copy of itself instead of being cropped.
   The Ken Burns move is then a moving crop window over that canvas: one affine
   resample per frame, with sub-pixel positions so slow moves do not judder. A
   "still" move keeps the whole picture in frame and does not move.
3. Video clips: ffmpeg decodes the segment, scales and crops it to the frame and
   applies the same LUT as a .cube file. Its sound is dropped.
4. Text over shots: lower-thirds (date, city if places are on, caption), a date
   stamp, or plain centered lines in the style's voice (voices.py), by style. Then
   the optional 2.39:1 letterbox bars.
5. Encode: raw RGB frames go to ffmpeg's stdin; libx264, yuv420p. With music, the
   track is cut to the film's length and faded out. In the deadpan style it is
   silent during statistics cards: a volume filter set to 0 between their start and
   end times.

Privacy: frames are drawn from pixels only. ffmpeg is told to write no metadata
(`-map_metadata -1`, no chapters, bitexact flags), so the mp4 carries no EXIF,
GPS, creation time or source file tags. tests/test_cardinal_film.py checks this.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cardinal import looks, render
from cardinal.styles import Style

FADE_SECONDS = 0.4
LETTERBOX_RATIO = 2.39
NUMBER_WORDS = ("one", "two", "three", "four", "five", "six")


@dataclass
class FilmSettings:
    width: int
    height: int
    fps: int
    style: Style
    look: looks.Look
    letterbox: bool
    text_over_shots: bool  # the trailer turns lower-thirds off
    cube_path: Path  # the look as a .cube file, for video clips


def frame_range(segment, fps: int) -> int:
    return round(segment.end * fps) - round(segment.start * fps)


def smoothstep(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# 1. Cards
# ---------------------------------------------------------------------------


def _centered(draw, y: int, text: str, face, fill, width: int) -> int:
    for line in render.wrap(draw, text, face, int(width * 0.8)):
        draw.text(((width - draw.textlength(line, font=face)) / 2, y), line, font=face, fill=fill)
        y += int(face.size * 1.3)
    return y


def plain_card_line(segment) -> str:
    """The one line a plain-text card shows: "Part 3. Dinners." for a chapter.

    documentary.py sets a chapter's line in the style's voice (voices.py), such as
    "Late summer." or "Round 2. Dinners."; without one, the card reads "Part N. Title."
    """
    text = segment.text
    if segment.kind == "chapter":
        return text.get("line") or f"Part {text['part']}. {text['title'].rstrip('.')}."
    if segment.kind == "stat":
        return text["line"]
    return text["title"]


def card_image(segment, s: FilmSettings):
    from PIL import Image, ImageDraw

    w, h = s.width, s.height
    unit = h / 1080  # sizes below are for 1080p and scale with the frame
    image = Image.new("RGB", (w, h), s.style.card_background)
    draw = ImageDraw.Draw(image)
    ink = s.style.card_ink
    muted = tuple(int(c * 0.65 + b * 0.35) for c, b in zip(ink, s.style.card_background))
    text = segment.text
    if s.style.plain_text:
        face = render.font(int(52 * unit))
        line = plain_card_line(segment)
        rows = len(render.wrap(draw, line, face, int(w * 0.8)))  # to center it vertically
        _centered(draw, int(h / 2 - rows * face.size * 0.65), line, face, ink, w)
    elif segment.kind == "title":
        _centered(draw, int(h * 0.44), text["title"], render.font(int(76 * unit), True), ink, w)
    elif segment.kind == "chapter":
        number = text["part"]
        label = f"Part {NUMBER_WORDS[number - 1] if number <= 6 else number}"
        y = _centered(draw, int(h * 0.36), label.upper(), render.font(int(30 * unit)), muted, w)
        y = _centered(draw, y + int(24 * unit), text["title"],
                      render.font(int(64 * unit), True), ink, w)
        _centered(draw, y + int(18 * unit), text["span"], render.font(int(32 * unit)), muted, w)
    else:  # end card
        y = _centered(draw, int(h * 0.24), text["title"], render.font(int(56 * unit), True), ink, w)
        y += int(40 * unit)
        for line in text["lines"]:
            y = _centered(draw, y, line, render.font(int(38 * unit)), ink, w) + int(28 * unit)
    return image


def card_frames(segment, s: FilmSettings):
    from PIL import Image

    image = card_image(segment, s)
    black = Image.new("RGB", image.size, (0, 0, 0))
    n = frame_range(segment, s.fps)
    fade = max(1, round(FADE_SECONDS * s.fps))
    for i in range(n):
        alpha = min(1.0, (i + 1) / fade, (n - i) / fade)
        yield image if alpha >= 1.0 else Image.blend(black, image, alpha)


# ---------------------------------------------------------------------------
# 2. Photos: canvas, grade, Ken Burns
# ---------------------------------------------------------------------------


def load_still(path: str, box: tuple[int, int]):
    """Open a photo upright as plain RGB, decoded at about the size we need."""
    from PIL import Image, ImageOps

    if path.lower().endswith((".heic", ".heif")):
        from pillow_heif import register_heif_opener

        register_heif_opener()
    with Image.open(path) as image:
        image.draft("RGB", box)  # JPEG decodes at 1/2, 1/4 or 1/8 size; no-op otherwise
        upright = ImageOps.exif_transpose(image).convert("RGB")
    # A fresh image holds the pixels only, no metadata from the source file.
    return Image.frombytes("RGB", upright.size, upright.tobytes())


def photo_canvas(image, size: tuple[int, int]):
    """Fill `size`: crop a landscape photo; set a portrait one on a blurred copy."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps

    w, h = size
    if image.width / image.height >= 1.2:
        return ImageOps.fit(image, size, Image.Resampling.BICUBIC)
    small = ImageOps.fit(image, (max(1, w // 8), max(1, h // 8)), Image.Resampling.BILINEAR)
    background = small.filter(ImageFilter.GaussianBlur(3)).resize(size, Image.Resampling.BILINEAR)
    background = ImageEnhance.Brightness(background).enhance(0.45)
    scale = h / image.height
    front = image.resize((max(1, round(image.width * scale)), h), Image.Resampling.BICUBIC)
    background.paste(front, ((w - front.width) // 2, 0))
    return background


def window(move: str, t: float, zoom: float) -> tuple[float, float, float]:
    """(center x, center y, width fraction) of the crop window at time t in [0, 1]."""
    if move == "still":
        return 0.5, 0.5, 1.0
    tight, t = 1.0 / zoom, smoothstep(t)
    if move == "in":
        return 0.5, 0.5, 1.0 + (tight - 1.0) * t
    if move == "out":
        return 0.5, 0.5, tight + (1.0 - tight) * t
    f = (1.0 + tight) / 2
    left, right = f / 2, 1.0 - f / 2
    cx = right + (left - right) * t if move == "left" else left + (right - left) * t
    return cx, 0.5, f


def ken_burns_frames(canvas, segment, s: FilmSettings):
    from PIL import Image

    n = frame_range(segment, s.fps)
    cw, ch = canvas.size
    for i in range(n):
        cx, cy, f = window(segment.move, i / max(1, n - 1), s.style.zoom)
        scale = f * cw / s.width
        left, top = (cx - f / 2) * cw, (cy - f / 2) * ch
        yield canvas.transform((s.width, s.height), Image.Transform.AFFINE,
                               (scale, 0, left, 0, scale, top), Image.Resampling.BILINEAR)


def photo_frames(segment, s: FilmSettings, look_filter):
    size = (round(s.width * s.style.zoom), round(s.height * s.style.zoom))
    try:
        image = load_still(segment.shot["path"], size)
    except (OSError, ValueError, ImportError):
        # A file moved or unreadable since indexing: a dark frame, not a failed film.
        from PIL import Image

        image = Image.new("RGB", size, (20, 20, 20))
    canvas = photo_canvas(image, size).filter(look_filter)
    yield from ken_burns_frames(canvas, segment, s)


# ---------------------------------------------------------------------------
# 3. Video clips
# ---------------------------------------------------------------------------


def video_frames(segment, s: FilmSettings):
    from PIL import Image

    n = frame_range(segment, s.fps)
    w, h = s.width, s.height
    vf = (f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
          f"fps={s.fps},lut3d=file={s.cube_path.name}")
    # cwd is the .cube's folder, so the filter argument holds no path to escape.
    process = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-ss", f"{segment.clip_start:.3f}", "-i",
         str(segment.shot["path"]), "-t", f"{segment.seconds + 1:.3f}", "-an", "-vf", vf,
         "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=s.cube_path.parent,
    )
    last = Image.new("RGB", (w, h), (20, 20, 20))
    for _ in range(n):
        data = process.stdout.read(w * h * 3)
        if len(data) == w * h * 3:
            last = Image.frombytes("RGB", (w, h), data)
        yield last  # a clip shorter than its segment holds its last frame
    process.stdout.close()
    process.kill()
    process.wait()


# ---------------------------------------------------------------------------
# 4. Text over shots and letterbox
# ---------------------------------------------------------------------------


def lower_third(lines: list[tuple[str, int, bool]], s: FilmSettings, bottom: int):
    """An RGBA strip with a soft dark gradient and shadowed text, and its y position."""
    from PIL import Image, ImageDraw

    unit = s.height / 1080
    height = int(260 * unit)
    strip = Image.new("RGBA", (s.width, height), (0, 0, 0, 0))
    gradient = np.linspace(0, 150, height, dtype=np.float32)[:, None].repeat(s.width, 1)
    strip.putalpha(Image.fromarray(gradient.astype(np.uint8)))
    draw = ImageDraw.Draw(strip)
    faces = [(text, render.font(int(size * unit), bold)) for text, size, bold in lines if text]
    y = height - int(56 * unit) - sum(int(f.size * 1.35) for _, f in faces)
    x = int(80 * unit)
    for text, face in faces:
        draw.text((x + 2, y + 2), text, font=face, fill=(0, 0, 0, 170))
        draw.text((x, y), text, font=face, fill=(245, 243, 238, 255))
        y += int(face.size * 1.35)
    return strip, bottom - height


def date_stamp(text: str, s: FilmSettings, bottom: int):
    from PIL import Image, ImageDraw

    unit = s.height / 1080
    face = render.font(int(40 * unit), True)
    strip = Image.new("RGBA", (int(420 * unit), int(80 * unit)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(strip)
    x = strip.width - draw.textlength(text, font=face) - int(10 * unit)
    draw.text((x + 2, 12), text, font=face, fill=(0, 0, 0, 150))
    draw.text((x, 10), text, font=face, fill=(255, 150, 40, 235))
    return strip, bottom - strip.height


def plain_lines(lines: list[str], s: FilmSettings, bottom: int):
    """Centered lines in plain white sans with a thin dark outline. No box behind them."""
    from PIL import Image, ImageDraw

    unit = s.height / 1080
    face = render.font(int(44 * unit))
    step = int(face.size * 1.4)
    height = step * len(lines) + int(80 * unit)
    strip = Image.new("RGBA", (s.width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(strip)
    y = 0
    for line in lines:
        x = (s.width - draw.textlength(line, font=face)) / 2
        draw.text((x, y), line, font=face, fill=(255, 255, 255, 255),
                  stroke_width=max(1, int(2 * unit)), stroke_fill=(0, 0, 0, 160))
        y += step
    return strip, bottom - height


def shot_overlay(segment, s: FilmSettings):
    """(RGBA image, (x, y)) to draw on every frame of a shot, or None."""
    shot = segment.shot
    # The lower-third's gradient runs down to the picture's edge; the stamp sits above it.
    bottom = s.height - letterbox_bar(s)
    dated = shot.get("time_source") != "mtime"
    when = shot["captured_at"]
    if s.style.plain_text and s.text_over_shots:
        # documentary.py sets the lines in the style's voice, on some shots only.
        lines = segment.text.get("lines")
        if not lines:
            return None
        image, y = plain_lines(lines, s, bottom)
        return image, (0, y)
    if s.style.lower_thirds and s.text_over_shots:
        top = " · ".join(t for t in (f"{when:%B} {when.day}, {when.year}" if dated else "",
                                     shot.get("city") or "") if t)
        image, y = lower_third([(top, 28, False), (segment.text.get("caption", ""), 40, True)],
                               s, bottom)
        return image, (0, y)
    if s.style.date_stamp and dated:
        image, y = date_stamp(f"{when.month} {when.day} '{when:%y}", s,
                              bottom - int(20 * s.height / 1080))
        return image, (s.width - image.width - int(60 * s.height / 1080), y)
    return None


def faded(overlay, steps: int) -> list:
    """The overlay at alpha 1/steps, 2/steps, ... 1, for fading it in and out."""
    image, position = overlay
    alpha = image.getchannel("A")
    out = []
    for k in range(1, steps + 1):
        copy = image.copy()
        copy.putalpha(alpha.point(lambda a, k=k: a * k // steps))
        out.append(copy)
    return out, position


def letterbox_bar(s: FilmSettings) -> int:
    if not s.letterbox:
        return 0
    return max(0, round((s.height - s.width / LETTERBOX_RATIO) / 2))


def apply_letterbox(frame, bar: int):
    if bar:
        frame.paste((0, 0, 0), (0, 0, frame.width, bar))
        frame.paste((0, 0, 0), (0, frame.height - bar, frame.width, frame.height))
    return frame


def shot_frames(segment, s: FilmSettings, look_filter):
    if segment.shot["media_type"] == "video":
        frames = video_frames(segment, s)
    else:
        frames = photo_frames(segment, s, look_filter)
    overlay = shot_overlay(segment, s)
    steps = max(1, round(FADE_SECONDS * s.fps))
    levels, position = faded(overlay, steps) if overlay else ([], None)
    n = frame_range(segment, s.fps)
    for i, frame in enumerate(frames):
        if levels:
            frame = frame.copy() if segment.shot["media_type"] == "video" else frame
            level = min(steps, i + 1, n - i)
            image = levels[level - 1]
            frame.paste(image, position, image)
        yield frame


# ---------------------------------------------------------------------------
# 5. Encode
# ---------------------------------------------------------------------------


def silences(segments: list) -> list[tuple[float, float]]:
    """(start, end) of each statistics card: the music drops out for these."""
    return [(seg.start, seg.end) for seg in segments if seg.kind == "stat"]


def audio_filter(fade_start: float, quiet: list[tuple[float, float]]) -> str:
    mutes = [f"volume=0:enable='between(t,{a:.3f},{b:.3f})'" for a, b in quiet]
    return ",".join([*mutes, f"afade=t=out:st={fade_start:.3f}:d=2.5"])


def encoder_command(s: FilmSettings, out: Path, seconds: float, music: Path | None,
                    music_seconds: float | None,
                    quiet: list[tuple[float, float]] = ()) -> list[str]:
    command = ["ffmpeg", "-y", "-v", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{s.width}x{s.height}",
               "-r", str(s.fps), "-i", "-"]
    if music is not None:
        command += ["-t", f"{seconds:.3f}", "-i", str(music)]
    command += ["-map", "0:v:0"]
    if music is not None:
        audible = min(seconds, music_seconds or seconds)
        fade_start = max(0.0, audible - 2.5)
        command += ["-map", "1:a:0", "-af", audio_filter(fade_start, quiet),
                    "-c:a", "aac", "-b:a", "192k"]
    command += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        # No metadata from any input, no chapters, no encoder or creation-time tags.
        "-map_metadata", "-1", "-map_chapters", "-1",
        "-metadata:s:v", "encoder=", "-metadata:s:a", "encoder=",
        "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact",
        "-movflags", "+faststart", "-t", f"{seconds:.3f}", str(out),
    ]
    return command


def segment_frames(segment, s: FilmSettings, look_filter):
    if segment.kind == "shot":
        return shot_frames(segment, s, look_filter)
    return card_frames(segment, s)


def render_film(segments: list, s: FilmSettings, out: Path, music: Path | None = None,
                music_seconds: float | None = None) -> dict:
    """Write the film to `out`. Returns frame counts."""
    looks.write_cube(s.look, s.cube_path)
    look_filter = looks.pillow_filter(s.look)
    bar = letterbox_bar(s)
    seconds = round(segments[-1].end * s.fps) / s.fps
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.stem + ".partial.mp4")
    quiet = silences(segments) if s.style.silent_stats else []
    command = encoder_command(s, partial, seconds, music, music_seconds, quiet)
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    frames = 0
    try:
        for segment in segments:
            for frame in segment_frames(segment, s, look_filter):
                process.stdin.write(apply_letterbox(frame, bar).tobytes())
                frames += 1
        process.stdin.close()
    except BrokenPipeError:
        pass
    error = process.stderr.read().decode(errors="replace")
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {error.strip()[-500:]}")
    partial.replace(out)
    return {"frames": frames, "seconds": round(frames / s.fps, 2)}
