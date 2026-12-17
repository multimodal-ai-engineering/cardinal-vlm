"""Image tiling for documents, charts and tables. Read top to bottom.

A 224 px view of a full page makes its text unreadable: one 16 px patch
covers several characters. Tiling gives the encoder more pixels without a new
encoder: cut the image into a grid of 224 px tiles, encode each tile like a
normal image, and add one 224 px view of the whole image for layout.

    image (W, H)
      -> choose_grid               (rows, cols), each 1..3, from the image size
      -> resize to (cols*224, rows*224), cut row by row
      -> rows*cols tiles + 1 global view, each (224, 224)
      -> vision encoder + pixel shuffle + connector, 49 tokens per view

In the token sequence each tile follows a plain-text marker, and the global
view follows "<global-img>" (the SmolVLM / Idefics3 layout, transformers
5.24.1 models/smolvlm/processing_smolvlm.py:_prompt_split_image):

    <row_1_col_1>[49 x P]<row_1_col_2>[49 x P]\\n
    <row_2_col_1>[49 x P]<row_2_col_2>[49 x P]\\n
    \\n<global-img>[49 x P]

SmolVLM's markers are added special tokens. Ours are ordinary text in the
SmolLM2 tokenizer (9 tokens per tile marker, 6 for the global one), so the
vocabulary and the embedding table stay as they are.

A 1 x 1 grid means "no tiles": one 224 view and no markers, exactly the
stage-2 layout. Photos always use it (pipeline/pack.py decides per row).

v0.3 (configs/track_b_v03_*.yaml) tiles at 512 px with a tile budget instead
of a per-side cap (`choose_grid_budget`): at most `max_tiles` tiles in any
shape, so a tall table gets 1 x 6 instead of being squeezed into 1 x 3. Every
caller goes through `grid_for(width, height, tiling_config)`, which picks
the rule the config names, so v0.2 checkpoints keep their exact grids.
"""

import math

from PIL import Image

TILE_SIZE = 224
MAX_GRID = 3
GLOBAL_MARKER = "\n<global-img>"


def choose_grid(
    width: int, height: int, tile: int = TILE_SIZE, max_grid: int = MAX_GRID, max_side=None
) -> tuple[int, int]:
    """(rows, cols) for an image of this size.

    1. Shrink (never enlarge) the image so its longer side is at most
       `max_side` (default max_grid * tile = 672 px). Eval passes the training
       store's max side, so an eval image gets the grid a training image of
       the same shape got.
    2. Each side gets round(side / tile) tiles, at least 1, at most max_grid.
       Rounding instead of ceil keeps upscaling small: a side is enlarged by at
       most 2n / (2n - 1), i.e. 1.33x for 2 tiles. A 300 px side gets 1 tile,
       not 2. Rounding each side on its own also follows the aspect ratio: a
       672 x 224 strip gets 1 x 3, a 448 x 672 page 3 x 2.
    """
    max_side = max_side or max_grid * tile
    scale = min(1.0, max_side / max(width, height))
    rows = math.floor(height * scale / tile + 0.5)
    cols = math.floor(width * scale / tile + 0.5)
    return min(max(rows, 1), max_grid), min(max(cols, 1), max_grid)


def side_tiles(length: float, tile: int, slack: float) -> int:
    """Tiles for one side: ceil(length / tile - slack), at least 1.

    `slack` is how much of a tile a side may lose to shrinking before it gets
    one more tile. With 512 px tiles, plain rounding would shrink a 672 px
    page to one 512 tile (24% of its pixels per side gone); with slack 0.2 it
    gets 2 tiles (upscaled, nothing lost), while a 600 px side (17% too long)
    still gets 1.
    """
    return max(1, math.ceil(length / tile - slack))


def choose_grid_budget(
    width: int, height: int, tile: int, max_tiles: int, slack: float = 0.2
) -> tuple[int, int]:
    """(rows, cols) with rows * cols <= max_tiles, any shape (v0.3 tiling).

    1. Shrink (never enlarge) the image to max_tiles tiles' worth of pixels,
       so a large photo of a page and a stored page of the same shape get
       the same grid.
    2. Each side gets `side_tiles` tiles.
    3. While over budget, take a tile from the side that is most upscaled
       relative to its pixels, which is the side that loses least.
    A 1:6 strip gets 1 x 6 (or 6 x 1), a square page 3 x 3, a 4:3 page 3 x 3
    or smaller.
    """
    scale = min(1.0, math.sqrt(max_tiles * tile * tile / (width * height)))
    w, h = width * scale, height * scale
    rows, cols = side_tiles(h, tile, slack), side_tiles(w, tile, slack)
    while rows * cols > max_tiles:
        # Upscaling of each side; on a tie (an image shrunk to exactly the
        # budget) the side with more tiles gives one up, so 4:3 gets 3 x 3, not 2 x 4.
        row_up, col_up = round(rows * tile / h, 3), round(cols * tile / w, 3)
        if cols == 1 or (rows > 1 and (row_up, rows) > (col_up, cols)):
            rows -= 1
        else:
            cols -= 1
    return rows, cols


def grid_for(width: int, height: int, tcfg: dict) -> tuple[int, int]:
    """The grid for an image under a `pack.tiling` config block.

    With `max_tiles` (v0.3): `choose_grid_budget`. Without it (v0.2):
    `choose_grid` with `max_grid` per side and the training store's `max_side`.
    """
    if tcfg.get("max_tiles"):
        return choose_grid_budget(
            width, height, tcfg["tile_size"], tcfg["max_tiles"], tcfg.get("slack", 0.2)
        )
    return choose_grid(width, height, tcfg["tile_size"], tcfg["max_grid"], tcfg.get("max_side"))


def view_count(grid: tuple[int, int]) -> int:
    """Views the encoder sees: the tiles plus the global view, or 1 for 1 x 1."""
    rows, cols = grid
    return 1 if rows * cols == 1 else rows * cols + 1


def cut_views(image: Image.Image, grid: tuple[int, int], tile: int = TILE_SIZE) -> list:
    """The views of one image, in the order their placeholders appear:
    tiles row by row, left to right, then the global view.

    The global view is the whole image squashed to tile x tile, as stage 2
    resized every image (pipeline/load.py:decode_resized), so a 1 x 1 grid
    gives exactly the stage-2 input.
    """
    image = image.convert("RGB")
    global_view = image.resize((tile, tile), Image.Resampling.BICUBIC)
    rows, cols = grid
    if rows * cols == 1:
        return [global_view]
    big = image.resize((cols * tile, rows * tile), Image.Resampling.BICUBIC)
    tiles = [
        big.crop((c * tile, r * tile, (c + 1) * tile, (r + 1) * tile))
        for r in range(rows)
        for c in range(cols)
    ]
    return tiles + [global_view]


def image_token_ids(grid: tuple[int, int], encode, image_tokens: int, image_token_id: int):
    """Token ids for one image: markers as text, each view as `image_tokens` placeholders.

    `encode(text) -> ids` is the tokenizer (pipeline/pack.py:encode). Returns
    (ids, is_marker): is_marker is 1 on marker tokens, 0 on placeholders. Both
    get loss mask 0; the flag is for tests and stats.
    """
    placeholders = [image_token_id] * image_tokens
    rows, cols = grid
    if rows * cols == 1:
        return placeholders, [0] * image_tokens
    ids, is_marker = [], []

    def add_text(text: str) -> None:
        tokens = encode(text)
        ids.extend(tokens)
        is_marker.extend([1] * len(tokens))

    def add_view() -> None:
        ids.extend(placeholders)
        is_marker.extend([0] * image_tokens)

    for r in range(rows):
        for c in range(cols):
            add_text(f"<row_{r + 1}_col_{c + 1}>")
            add_view()
        add_text("\n")
    add_text(GLOBAL_MARKER)
    add_view()
    return ids, is_marker
