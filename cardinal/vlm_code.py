"""Where Cardinal gets the VLM code (`read`, `ask` and film captions use it).

The model is written once, in the repo's top-level model/ folder, which train/,
eval/ and the tests import as `model`. An installed package must not claim a name
that generic, so the wheel ships the same files as `cardinal._vlm` (see
[tool.hatch.build.targets.wheel.force-include] in pyproject.toml). In the repo
there is no cardinal/_vlm folder, so this falls back to `model`.

Import this module inside functions: it loads torch.
"""

from importlib.util import find_spec

if find_spec("cardinal._vlm") is not None:
    from cardinal._vlm import attention, lm, tiling, vision, vlm
else:
    from model import attention, lm, tiling, vision, vlm

__all__ = ["attention", "lm", "tiling", "vision", "vlm"]
