"""Read cardinal/config.toml, the one settings file shipped with Cardinal."""

import tomllib
from functools import lru_cache
from importlib import resources


@lru_cache(maxsize=1)
def load() -> dict:
    return tomllib.loads(resources.files("cardinal").joinpath("config.toml").read_text())
