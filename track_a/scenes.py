"""Track A synthetic scenes.

A scene is a 64x64 RGB image with 1 to 5 colored shapes placed on a 3x3 grid,
plus at most one capital letter. Each scene comes with a caption and 3 to 5
question/answer pairs computed from the scene description, so every answer is
correct by construction.

Everything is driven by one integer seed. The same seed gives the same pixels,
caption and questions on every machine, which lets the data pipeline treat
scenes like any other image source (hash them, dedup them, decontaminate them).

Usage:
    scene = make_scene(seed=7)
    scene.image.save("scene.png")
    print(scene.caption, scene.qa)
"""

import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw, ImageFont

SIZE = 64
GRID = 3
CELL = SIZE / GRID
BACKGROUND = (235, 235, 235)
GLYPH_COLOR = (20, 20, 20)

SHAPES = ["circle", "square", "triangle"]
COLORS = {
    "red": (220, 40, 40),
    "green": (40, 170, 60),
    "blue": (40, 80, 220),
    "yellow": (240, 210, 40),
    "purple": (140, 60, 180),
    "orange": (245, 140, 30),
}
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ROW_NAMES = ["top", "middle", "bottom"]
COL_NAMES = ["left", "middle", "right"]

MAX_OBJECTS = 5
GLYPH_PROBABILITY = 0.5
OBJECT_RADIUS = 8

# Eval scenes use seeds from this offset up. Training seeds stay below it, so
# the two splits never share a seed. They can still produce the same picture by
# chance (small scenes have few variations); the decontamination stage catches
# those by hash.
EVAL_SEED_OFFSET = 1_000_000


@dataclass(frozen=True)
class SceneObject:
    shape: str
    color: str
    row: int
    col: int

    @property
    def name(self) -> str:
        return f"{self.color} {self.shape}"


@dataclass
class Scene:
    seed: int
    image: Image.Image
    objects: list[SceneObject]
    glyph: str | None
    glyph_cell: tuple[int, int] | None
    caption: str
    qa: list[tuple[str, str]] = field(default_factory=list)


def cell_name(row: int, col: int) -> str:
    if row == 1 and col == 1:
        return "center"
    return f"{ROW_NAMES[row]} {COL_NAMES[col]}"


def cell_center(row: int, col: int) -> tuple[float, float]:
    return ((col + 0.5) * CELL, (row + 0.5) * CELL)


# ---------------------------------------------------------------------------
# Sampling the scene layout
# ---------------------------------------------------------------------------


def sample_layout(rng: random.Random) -> tuple[list[SceneObject], str | None, tuple | None]:
    """Pick objects, an optional letter, and distinct grid cells for each."""
    n_objects = rng.randint(1, MAX_OBJECTS)
    has_glyph = rng.random() < GLYPH_PROBABILITY

    # Each (color, shape) pair appears at most once, so "the red circle" always
    # refers to a single object and questions stay unambiguous.
    pairs = [(c, s) for c in COLORS for s in SHAPES]
    chosen_pairs = rng.sample(pairs, n_objects)

    cells = [(r, c) for r in range(GRID) for c in range(GRID)]
    chosen_cells = rng.sample(cells, n_objects + int(has_glyph))

    objects = [
        SceneObject(shape=s, color=c, row=r, col=col)
        for (c, s), (r, col) in zip(chosen_pairs, chosen_cells[:n_objects])
    ]
    glyph = rng.choice(LETTERS) if has_glyph else None
    glyph_cell = chosen_cells[-1] if has_glyph else None
    return objects, glyph, glyph_cell


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def draw_object(draw: ImageDraw.ImageDraw, obj: SceneObject) -> None:
    x, y = cell_center(obj.row, obj.col)
    r = OBJECT_RADIUS
    fill = COLORS[obj.color]
    if obj.shape == "circle":
        draw.ellipse([x - r, y - r, x + r, y + r], fill=fill)
    elif obj.shape == "square":
        draw.rectangle([x - r, y - r, x + r, y + r], fill=fill)
    elif obj.shape == "triangle":
        draw.polygon([(x, y - r), (x + r, y + r), (x - r, y + r)], fill=fill)
    else:
        raise ValueError(f"unknown shape {obj.shape}")


def draw_glyph(draw: ImageDraw.ImageDraw, letter: str, row: int, col: int) -> None:
    # Pillow's bundled default font, so rendering does not depend on which
    # fonts the machine has installed.
    font = ImageFont.load_default(size=16)
    x, y = cell_center(row, col)
    draw.text((x, y), letter, fill=GLYPH_COLOR, font=font, anchor="mm")


def render(objects: list[SceneObject], glyph: str | None, glyph_cell: tuple | None) -> Image.Image:
    image = Image.new("RGB", (SIZE, SIZE), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for obj in objects:
        draw_object(draw, obj)
    if glyph is not None:
        draw_glyph(draw, glyph, *glyph_cell)
    return image


# ---------------------------------------------------------------------------
# Text: caption and question/answer pairs
# ---------------------------------------------------------------------------


def make_caption(objects: list[SceneObject], glyph: str | None, glyph_cell: tuple | None) -> str:
    # Reading order (top to bottom, left to right) keeps captions stable.
    ordered = sorted(objects, key=lambda o: (o.row, o.col))
    parts = [f"a {o.name} at the {cell_name(o.row, o.col)}" for o in ordered]
    if glyph is not None:
        parts.append(f"the letter {glyph} at the {cell_name(*glyph_cell)}")
    if len(parts) == 1:
        body = parts[0]
    else:
        body = ", ".join(parts[:-1]) + " and " + parts[-1]
    return body[0].upper() + body[1:] + "."


def count_question(objects: list[SceneObject]) -> tuple[str, str]:
    return ("How many shapes are there?", str(len(objects)))


def shape_count_question(objects: list[SceneObject], rng: random.Random) -> tuple[str, str]:
    shape = rng.choice(SHAPES)
    n = sum(o.shape == shape for o in objects)
    return (f"How many {shape}s are there?", str(n))


def glyph_question(glyph: str | None, rng: random.Random) -> tuple[str, str]:
    if glyph is None:
        return ("Is there a letter in the image?", "no")
    if rng.random() < 0.5:
        return ("Is there a letter in the image?", "yes")
    return ("What letter is shown?", glyph)


def color_questions(objects: list[SceneObject]) -> list[tuple[str, str]]:
    # Only ask about a shape that appears once; otherwise "the circle" is ambiguous.
    out = []
    for o in objects:
        if sum(p.shape == o.shape for p in objects) == 1:
            out.append((f"What color is the {o.shape}?", o.color))
    return out


def shape_questions(objects: list[SceneObject]) -> list[tuple[str, str]]:
    out = []
    for o in objects:
        if sum(p.color == o.color for p in objects) == 1:
            out.append((f"What shape is the {o.color} object?", o.shape))
    return out


def position_questions(objects: list[SceneObject]) -> list[tuple[str, str]]:
    # Only compare objects in different columns (or rows); "left of" is
    # undefined for two objects stacked in the same column.
    out = []
    for a in objects:
        for b in objects:
            if a is b:
                continue
            if a.col != b.col:
                answer = "yes" if a.col < b.col else "no"
                out.append((f"Is the {a.name} left of the {b.name}?", answer))
            if a.row != b.row:
                answer = "yes" if a.row < b.row else "no"
                out.append((f"Is the {a.name} above the {b.name}?", answer))
    return out


def make_qa(
    objects: list[SceneObject], glyph: str | None, rng: random.Random
) -> list[tuple[str, str]]:
    """Return 3 to 5 QA pairs. Counting and the letter question are always included."""
    fixed = [count_question(objects), glyph_question(glyph, rng)]
    optional = [shape_count_question(objects, rng)]
    optional += color_questions(objects) + shape_questions(objects) + position_questions(objects)
    rng.shuffle(optional)
    n_total = rng.randint(3, 5)
    return fixed + optional[: n_total - len(fixed)]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def layout_key(seed: int) -> str:
    """The scene parameters of a seed as one string: objects, cells and the letter.

    Two seeds with the same key render the same picture. Decontamination
    compares these keys between training and eval scenes. It reads only the
    layout, so it does not depend on how the pixels are drawn or encoded.
    make_scene calls sample_layout first with a fresh Random(seed), so the
    layout here is the one make_scene draws.
    """
    objects, glyph, glyph_cell = sample_layout(random.Random(seed))
    parts = sorted(f"{o.color} {o.shape}@{o.row},{o.col}" for o in objects)
    if glyph is not None:
        parts.append(f"letter {glyph}@{glyph_cell[0]},{glyph_cell[1]}")
    return ";".join(parts)


def make_scene(seed: int) -> Scene:
    # A private Random instance: the result depends only on the seed, never on
    # global random state touched elsewhere in the program.
    rng = random.Random(seed)
    objects, glyph, glyph_cell = sample_layout(rng)
    image = render(objects, glyph, glyph_cell)
    caption = make_caption(objects, glyph, glyph_cell)
    qa = make_qa(objects, glyph, rng)
    return Scene(seed, image, objects, glyph, glyph_cell, caption, qa)
