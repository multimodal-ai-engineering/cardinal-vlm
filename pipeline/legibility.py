"""Which stage-2 tasks a 224 px model can see (maintainer rule, Nov 26).

SigLIP reads every image as a 224x224 square, with no tiling until v0.2. A
turn is kept only if what it asks about is visible at that size; the rest is
deferred (kept on the Volume for v0.2, not trained on). Two kinds of rule:

1. By task type, for sources whose questions follow templates:
   - kept: page type, layout and region, chart type, trend, largest or
     smallest series, counts of marks, yes/no comparisons, scene objects.
   - deferred: reading a value, a cell or a small label (numbers with
     decimals, names of table cells, dense document text, code).
2. By estimated text height, where an OCR box or the text itself is known:
   the height a glyph has after the image is resized to `side` x `side`.
   Kept if it is at least `min_text_px` (and, for code, the glyph width is at
   least `min_glyph_width_px`).
3. By text height in the tiles (v0.3.2 photo text, pipeline/photo_text.py):
   the same test, but the height is measured in the 512 px tiles the v0.3
   model reads for that image's grid (`tile_text_px`), not in one square.

Every function returns (kept turns, deferred turns). A turn is
[question, answer, group]; `group` names the conversation it belongs to
(pack.py splits each group into conversations of 2-5 turns).
"""

import re

from model.tiling import grid_for

YES_NO = {"yes", "no"}


def norm(answer: str) -> str:
    return answer.strip().lower().rstrip(".")


def is_small_count(question: str, answer: str, max_count: int) -> bool:
    a = norm(answer)
    return question.lower().startswith("how many") and a.isdigit() and int(a) <= max_count


def by_answer_type(turns: list[list[str]], lcfg: dict) -> tuple[list, list]:
    """plotqa, mapqa: keep yes/no answers and small counts of marks; defer value and label reads."""
    kept, deferred = [], []
    for q, a, g in turns:
        legible = norm(a) in YES_NO or is_small_count(q, a, lcfg["max_count"])
        (kept if legible else deferred).append([q, a, g])
    return kept, deferred


def keep_all(turns: list, lcfg: dict) -> tuple[list, list]:
    """Scenes and photos (CLEVR, CLEVR-Math): objects, not text."""
    return turns, []


def defer_all(turns: list, lcfg: dict) -> tuple[list, list]:
    """Table cell values and dense document text (robut_wtq, tat_qa, finqa)."""
    return [], turns


def text_px(box_height: float, image_height: float, lcfg: dict) -> float:
    """Height of a text box after the image is resized to side x side."""
    return box_height / image_height * lcfg["side"]


def tile_text_px(box_height: float, width: int, height: int, tcfg: dict) -> float:
    """Height of a text box in the tiles the v0.3 model reads (v0.3.2 photo text).

    `text_px` measures against one square of `side` px. A tiled model sees
    the image resized to (cols x tile, rows x tile) and cut into tiles, with
    the grid from model/tiling.py:grid_for, so a box `box_height` px tall in a
    `width` x `height` image is box_height * rows * tile / height px tall
    there. `tcfg` is a `pack.tiling` block (tile_size, max_tiles, slack).
    """
    rows, _ = grid_for(width, height, tcfg)
    return box_height * rows * tcfg["tile_size"] / height


def code_is_legible(code: str, lcfg: dict) -> bool:
    """Code rendered to fill the image: glyph height ~ 0.7 x line pitch, width ~ side / chars."""
    lines = code.rstrip("\n").split("\n") or [""]
    height = 0.7 * lcfg["side"] / len(lines)
    width = lcfg["side"] / max(1, max(len(line) for line in lines))
    return height >= lcfg["min_text_px"] and width >= lcfg["min_glyph_width_px"]


def strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)
