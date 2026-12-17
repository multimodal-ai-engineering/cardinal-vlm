"""Card plugins. Each card is one file in this folder with one function:

    def card(index) -> dict | None

`index` is a read-only CardIndex (cardinal/card_index.py). The function returns the
card's data, or None (or {"skip": "reason"}) when the card has nothing to show.
A card file may set ORDER (an int, default 100) to place itself in the deck.
Files whose names start with "_" are not cards.

The returned dict:
    title     short heading, required
    headline  one large line, optional
    lines     list of short lines, optional
    images    list of {"path": ..., "caption": ...}, optional (still images only)
    note      small print: how a number was computed, optional

See docs/cardinal/writing_a_card.md.
"""

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ORDER = 100


@dataclass
class Card:
    id: str  # the file name without .py
    order: int
    run: Callable


def discover(folders: list[Path] | None = None) -> list[Card]:
    """Load every card file in `folders` (default: this folder), sorted by ORDER then id."""
    folders = folders or [Path(__file__).parent]
    found = {}
    for folder in folders:
        for path in sorted(Path(folder).glob("*.py")):
            if path.name.startswith("_"):
                continue
            module = _load(path)
            if callable(getattr(module, "card", None)):
                found[path.stem] = Card(path.stem, int(getattr(module, "ORDER", DEFAULT_ORDER)),
                                        module.card)
    return sorted(found.values(), key=lambda c: (c.order, c.id))


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"cardinal.cards.{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
