"""Draw a card's data onto a 1080x1920 (9:16) PNG.

Layout, top to bottom: title, headline, lines, pictures, note, footer. Text wraps to
the page width. Pictures fill the space left between the lines and the note.

Privacy: the PNG is drawn on a new blank canvas and saved with no metadata, so no
EXIF, GPS or text chunks from the source photos can reach the export. Pictures are
copied pixel by pixel; only their pixels travel.
"""

from importlib import resources
from pathlib import Path

WIDTH, HEIGHT = 1080, 1920
MARGIN = 90
BACKGROUND = (248, 246, 241)
INK = (28, 28, 30)
MUTED = (100, 100, 104)
ACCENT = (178, 34, 52)  # cardinal red, for the headline

TITLE_SIZE, HEADLINE_SIZE, LINE_SIZE, NOTE_SIZE, CAPTION_SIZE = 56, 88, 46, 30, 34
GAP = 36


def font(size: int, bold: bool = False):
    from PIL import ImageFont

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = resources.files("cardinal").joinpath("data/fonts", name)
    return ImageFont.truetype(str(path), size)


def wrap(draw, text: str, face, width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=face) <= width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    return lines + ([current] if current else [])


def draw_text(draw, y: int, text: str, face, fill, line_gap: int = 12) -> int:
    """Draw wrapped text starting at y. Returns the y below it."""
    for line in wrap(draw, text, face, WIDTH - 2 * MARGIN):
        draw.text((MARGIN, y), line, font=face, fill=fill)
        y += face.size + line_gap
    return y


def text_height(draw, text: str, face, line_gap: int = 12) -> int:
    return len(wrap(draw, text, face, WIDTH - 2 * MARGIN)) * (face.size + line_gap)


def open_still(path: str):
    """Open a photo as plain RGB pixels, upright. HEIC needs pillow-heif."""
    from PIL import Image, ImageOps

    if path.lower().endswith((".heic", ".heif")):
        from pillow_heif import register_heif_opener

        register_heif_opener()
    with Image.open(path) as image:
        upright = ImageOps.exif_transpose(image).convert("RGB")
    # A fresh image holds the pixels only, no info dict carried from the source.
    return Image.frombytes("RGB", upright.size, upright.tobytes())


def fit(image, box_w: int, box_h: int):
    """Center-crop to the box aspect, then resize."""
    from PIL import ImageOps

    return ImageOps.fit(image, (box_w, box_h))


def draw_pictures(canvas, draw, images: list[dict], top: int, bottom: int) -> None:
    if not images or bottom - top < 200:
        return
    columns = 1 if len(images) == 1 else 3
    rows = -(-len(images) // columns)
    caption_h = CAPTION_SIZE + 14 if any(i.get("caption") for i in images) else 0
    cell_w = (WIDTH - 2 * MARGIN - (columns - 1) * 24) // columns
    cell_h = min(cell_w if columns > 1 else 1100, (bottom - top) // rows - caption_h - 24)
    caption_face = font(CAPTION_SIZE)
    for n, item in enumerate(images):
        x = MARGIN + (n % columns) * (cell_w + 24)
        y = top + (n // columns) * (cell_h + caption_h + 24)
        try:
            picture = fit(open_still(item["path"]), cell_w, cell_h)
        except (OSError, ValueError, ImportError):
            # A missing or unreadable file leaves a gray box instead of failing the card.
            draw.rectangle([x, y, x + cell_w, y + cell_h], fill=(220, 220, 220))
        else:
            canvas.paste(picture, (x, y))
        if item.get("caption"):
            draw.text((x, y + cell_h + 8), item["caption"], font=caption_face, fill=MUTED)


def render(data: dict, out: Path, footer: str = "Cardinal") -> Path:
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    y = MARGIN + 40
    y = draw_text(draw, y, data["title"], font(TITLE_SIZE, bold=True), INK) + GAP
    if data.get("headline"):
        y = draw_text(draw, y, data["headline"], font(HEADLINE_SIZE, bold=True), ACCENT) + GAP
    for line in data.get("lines", []):
        y = draw_text(draw, y, line, font(LINE_SIZE), INK) + 20
    note_face, footer_face = font(NOTE_SIZE), font(NOTE_SIZE)
    footer_y = HEIGHT - MARGIN - NOTE_SIZE
    note_y = footer_y - GAP - text_height(draw, data.get("note", ""), note_face)
    draw_pictures(canvas, draw, data.get("images", []), y + GAP, note_y - GAP)
    if data.get("note"):
        draw_text(draw, note_y, data["note"], note_face, MUTED)
    draw.text((MARGIN, footer_y), footer, font=footer_face, fill=MUTED)
    out.parent.mkdir(parents=True, exist_ok=True)
    # No exif=, pnginfo= or icc_profile=: the file carries pixels and nothing else.
    canvas.save(out, format="PNG", optimize=True)
    return out
