"""Where Cardinal keeps its data.

Everything Cardinal writes (models, index, run stats) lives under one folder so the
user can delete it all with `cardinal forget`. The folder is ~/.cardinal unless the
CARDINAL_HOME environment variable points somewhere else.
"""

import os
import shutil
from pathlib import Path


def data_root() -> Path:
    override = os.environ.get("CARDINAL_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".cardinal"


def models_dir() -> Path:
    return data_root() / "models"


def index_dir() -> Path:
    return data_root() / "index"


def runs_dir() -> Path:
    return data_root() / "runs"


def overrides_file() -> Path:
    """The user's include choices. Kept outside the index so re-indexing never loses them."""
    return data_root() / "overrides.json"


def cards_out_dir() -> Path:
    return data_root() / "out" / "cards"


def film_out_dir() -> Path:
    return data_root() / "out" / "film"


def export_dir() -> Path:
    """Cards the user picked in `cardinal serve`."""
    return data_root() / "out" / "export"


def year_table(year: int | str) -> Path:
    return index_dir() / f"{year}.lance"


def forget() -> bool:
    """Delete the whole data root. Returns True if something was deleted."""
    root = data_root()
    if not root.exists():
        return False
    # Guard against a CARDINAL_HOME that points at a home directory or filesystem root.
    if root == Path.home() or root == Path(root.anchor):
        raise RuntimeError(f"refusing to delete {root}")
    shutil.rmtree(root)
    return True
